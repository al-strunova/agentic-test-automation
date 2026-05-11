import asyncio
import traceback

import config
from utils import TicketUtils
from .api_execution_agent import ApiExecutionAgent


class ApiExecutor:
    def __init__(self, jira_client):
        """Initialize API executor with JIRA client"""
        self.jira_client = jira_client
        self.ticket_utils = TicketUtils()
        self.execution_agent = ApiExecutionAgent()

    def process_ticket(self, issue):
        """Process a bug ticket and execute API tests"""
        try:
            print(f"\n{'=' * 70}")
            print(f"API EXECUTION: {issue.key}")
            print(f"{'=' * 70}")

            # 1. Analyze bug ticket
            ticket_context = self.ticket_utils.analyze_ticket(issue)
            print(f"  Project: {ticket_context['project']}")

            # 2. Find linked test plan and get its content
            test_plan, test_strategy_text = self._get_linked_test_plan_content(issue)
            if not test_plan:
                print(f"  ERROR: No linked test plan found for {issue.key}")
                return
            print(f"  Found test plan: {test_plan.key}")
            print(f"  Test strategy loaded: {len(test_strategy_text)} chars")

            # 3. Get collection names for project
            project = ticket_context['project']
            collections_config = config.PROJECT_POSTMAN_CONFIG.get(project, {})
            if not collections_config:
                print(f"  ERROR: No Postman collections configured for project {project}")
                return

            collection_names = list(collections_config.keys())
            print(f"  Collections: {collection_names}")

            # 4. Execute via TestExecutionAgent
            result = asyncio.run(
                self.execution_agent.execute_strategy(
                    test_strategy=test_strategy_text,
                    ticket_context=ticket_context,
                    collection_names=collection_names
                )
            )

            # 5. Print report (JIRA posting later)
            print(f"\n  Execution result: {result.get('status', 'unknown')}")

            # 6. Post report as comment to Test Plan  # ADD THESE LINES
            if result.get('report'):
                # Delete previous execution report comments
                for comment in test_plan.fields.comment.comments:
                    if 'TEST EXECUTION REPORT' in (comment.body or ''):
                        comment.delete()

                self.jira_client.add_comment(test_plan.key, f"{{noformat}}\n{result['report']}\n{{noformat}}")
                print(f"  Added execution report to {test_plan.key}")

            # 7. Add executed label
            self._add_executed_label(issue, result.get('status', 'unknown'))
            self._add_executed_label(test_plan, result.get('status', 'unknown'))

        except Exception as e:
            print(f"  Processing failed: {e}")
            traceback.print_exc()

    def _get_linked_test_plan_content(self, issue):
        """
        Find linked test plan and return its content.

        Identifies test plan by:
        - Has API_TEST_LABEL label
        - Summary starts with 'Test Plan:'

        Returns:
            Tuple of (test_plan_issue, content_text) or (None, None)
        """
        if not hasattr(issue.fields, 'issuelinks'):
            return None, None

        for link in issue.fields.issuelinks:
            # Get linked issue (could be inward or outward depending on link direction)
            linked_issue = getattr(link, 'outwardIssue', None) or getattr(link, 'inwardIssue', None)

            if not linked_issue:
                continue

            summary = linked_issue.fields.summary or ''

            # Check title
            if not summary.startswith('Test Plan:'):
                continue

            # Fetch full issue to get labels, description, comments
            full_issue = self.jira_client.issue(linked_issue.key, expand='comment')

            # Check label
            labels = full_issue.fields.labels or []
            if config.API_TEST_LABEL not in labels:
                continue

            # Build content: description + comments
            content_parts = []

            if full_issue.fields.description:
                content_parts.append(full_issue.fields.description)

            comments = self.ticket_utils._get_comments(full_issue)
            if comments:
                content_parts.append("\n--- Comments ---")
                content_parts.append(comments)

            content = "\n\n".join(content_parts)

            # Mask all PII (tenant IDs, emails, phones, accounts, names) before sending to Agent 2
            content, _ = self.ticket_utils._mask_pii(content)

            return full_issue, content

        return None, None

    def _add_executed_label(self, issue, status):
        """Add API_EXECUTED_LABEL to issue"""
        if status == 'passed_full':
            label = config.API_EXECUTED_LABEL
        elif status == 'passed_partial':
            label = config.API_EXEC_PARTIAL_LABEL
        else:
            label = config.API_EXEC_FAILED_LABEL

        try:
            # Check if ticket is closed/done - can't modify labels
            issue_status = issue.fields.status.name.lower()
            closed_statuses = ['done', "closed", "resolved", "complete", "cancelled", "won't do", "not a bug"]
            if any(s in issue_status for s in closed_statuses):
                print(f"  Skipping label for {issue.key} (status: {issue.fields.status.name})")
                return

            labels = list(issue.fields.labels or [])
            all_exec_labels = {config.API_EXECUTED_LABEL, config.API_EXEC_FAILED_LABEL, config.API_EXEC_PARTIAL_LABEL}
            labels = [l for l in labels if l not in all_exec_labels]

            labels.append(label)
            issue.update(fields={'labels': labels})
            print(f"  Added '{label}' to {issue.key}")
        except Exception as e:
            # Handle "field cannot be set" errors gracefully
            if "cannot be set" in str(e).lower() or "not on the appropriate screen" in str(e).lower():
                print(f"  Skipping label for {issue.key} (field not editable)")
            else:
                print(f"  WARNING: Failed to add label to {issue.key}: {e}")
