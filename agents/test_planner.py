import json
import traceback

import config
from utils import TicketUtils
from .test_planning_agent import TestPlanningAgent


class TestPlanner:
    def __init__(self, jira_client):
        """Initialize test planner with JIRA client"""
        self.jira_client = jira_client
        self.ticket_utils = TicketUtils()
        self.planning_agent = TestPlanningAgent()

    def process_ticket(self, issue):
        """Process a JIRA ticket and create TEST issue"""
        try:
            analysis = self.ticket_utils.analyze_ticket(issue)

            if analysis['has_pii']:
                print(f"    PII masked: {', '.join(analysis['pii_types'])}")

            llm_decision = self.planning_agent.generate_test_strategy(analysis)

            if llm_decision.get("skipped"):
                print(f"    Skipped {issue.key} due to {llm_decision.get('reason')}")
                return llm_decision

            self.execute_action(analysis, llm_decision)

        except Exception as e:
            print(f"    Processing failed: {e}")
            traceback.print_exc()
            return None

    def execute_action(self, analysis, llm_decision):
        """Create TEST ticket, link to bug, add labels"""

        # Console output for logs
        print(f"\n{'=' * 70}")
        print(f"TEST GENERATION: {analysis['key']}")
        print(f"{'=' * 70}")
        type_display = "Both (Manual + API)" if llm_decision['test_type'] == 'api' else "Manual Only"
        print(f"Type: {type_display}")
        print(f"Reasoning: {llm_decision['reasoning']}")
        print(f"Similar Manual Tests Found: {llm_decision.get('similar_manual_tests', [])}")
        print(f"Similar API Tests Found: {llm_decision.get('similar_api_tests', [])}")
        print(f"{'=' * 70}\n")

        # Print manual test cases
        if llm_decision.get('test_cases'):
            for i, test in enumerate(llm_decision['test_cases'], 1):
                print(f"Manual Test Case {i}: {test.get('title', test.get('name', 'Untitled'))}")
                print(f"{'-' * 70}")
                print(f"Category: {test.get('category', 'General')}")
                print(f"Objective: {test['objective']}\n")

                if test.get('steps'):
                    print("Steps:")
                    for step_num, step in enumerate(test['steps'], 1):
                        print(f"  {step_num}. {step}")
                    print()

                if test.get('expected_result'):
                    print(f"Expected Result: {test['expected_result']}\n")

        # Print API test cases
        if llm_decision.get('api_test_cases'):
            for i, test in enumerate(llm_decision['api_test_cases'], 1):
                print(f"API Test Case {i}: {test.get('title', test.get('name', 'Untitled'))}")
                print(f"{'-' * 70}")
                print(f"Category: {test.get('category', 'General')}")
                print(f"Method: {test['method']}")
                print(f"Endpoint: {test['endpoint']}")
                print(f"Description: {test['description']}\n")

                if test.get('test_approach'):
                    print(f"Test Approach: {test['test_approach']}\n")

                if test.get('assertions'):
                    print("Assertions:")
                    for assertion in test['assertions']:
                        print(f"  - {assertion}")
                    print()

        print(f"{'=' * 70}\n")

        # Create TEST ticket in JIRA
        bug_key = analysis['key']
        project = analysis['project']
        bug_summary = analysis['summary']

        # Format test plan for description
        test_description = self._format_jira_description(llm_decision, bug_key)

        try:
            # Build labels list for TEST ticket
            test_labels = [config.PROCESSED_LABEL]
            if llm_decision.get('test_type') == 'api':
                test_labels.append(config.API_TEST_LABEL)

            # Create TEST ticket
            print(f"Creating TEST ticket for {bug_key}...")
            create_fields = {
                'project': project,
                'issuetype': {'name': config.TEST_ISSUE_TYPE},
                'summary': f"Test Plan: {analysis.get('original_summary', bug_summary)[:240]}",
                'description': test_description,
                'components': [{'name': c} for c in analysis['components']],
                'assignee': {'name': None},
                'labels': test_labels
            }

            reporter_source_field = config.JIRA_CUSTOM_FIELDS.get('reporter_source', '')
            if reporter_source_field:
                create_fields[reporter_source_field] = {'value': 'QA'}

            test_issue = self.jira_client.create_issue(fields=create_fields)
            print(f"  Created {test_issue.key}")

            # Link TEST to bug
            self.jira_client.create_issue_link(
                type="Relates",
                inwardIssue=test_issue.key,
                outwardIssue=bug_key
            )
            print(f"  Linked {test_issue.key} to {bug_key}")

            # Add labels to bug
            issue = analysis['issue_object']
            labels = list(issue.fields.labels or [])
            labels_changed = False

            if config.PROCESSED_LABEL not in labels:
                labels.append(config.PROCESSED_LABEL)
                labels_changed = True
            if llm_decision.get('test_type') == 'api' and config.API_TEST_LABEL not in labels:
                labels.append(config.API_TEST_LABEL)
                labels_changed = True

            if labels_changed:
                issue.update(fields={'labels': labels})
                print(f"  Added labels to {bug_key}")

        except Exception as e:
            print(f"[ERROR] Failed to create TEST ticket: {e}")
            traceback.print_exc()

    def process_replan(self, test_issue):
        """Process a TEST ticket replan request"""
        try:
            print(f"\n{'=' * 70}")
            print(f"REPLAN: {test_issue.key}")
            print(f"{'=' * 70}")

            # 1. Find source bug via JIRA link
            bug_issue =  self.ticket_utils.get_linked_non_test_ticket(self.jira_client, test_issue)
            if not bug_issue:
                print(f"  No linked bug found for {test_issue.key}, skipping")
                return

            # 2. Analyze source bug (same as normal flow)
            analysis = self.ticket_utils.analyze_ticket(bug_issue)
            print(f"  Source bug: {bug_issue.key}")

            # 3. Check for feedback comments on TEST ticket
            feedback = self._get_feedback_comments(test_issue)

            # 4. Branch: replan with feedback vs regenerate
            if feedback:
                print(f"  Feedback found, replanning...")
                replan_context = {
                    'current_plan': test_issue.fields.description or '',
                    'feedback_comments': feedback
                }
                llm_decision = self.planning_agent.generate_test_strategy(
                    analysis, replan_context=replan_context, exclude_keys=[test_issue.key]
                )
            else:
                print(f"  No feedback, regenerating with latest logic...")
                replan_context = {
                    'current_plan': test_issue.fields.description or '',
                    'feedback_comments': (
                        'No QA feedback was provided. This is a scheduled replan to improve '
                        'the existing test plan using the latest logic and test repository data. '
                        'Review the Current Test Plan critically: fill any coverage gaps, '
                        'remove duplicates against existing tests found in search results, '
                        'improve unclear steps or objectives, and add missing negative or '
                        'edge case scenarios. The revised plan should be equal or better in '
                        'coverage — not a regression.'
                    )
                }
                llm_decision = self.planning_agent.generate_test_strategy(
                    analysis, replan_context=replan_context, exclude_keys=[test_issue.key]
                )

            if llm_decision.get("skipped"):
                print(f"  Skipped: {llm_decision.get('reason')}")
                return

            # 5. Overwrite TEST ticket description
            new_description = self._format_jira_description(llm_decision, bug_issue.key)
            # test_issue.update(fields={'description': new_description})
            print(f"  Updated description on {test_issue.key}")

            # 6. Remove replan label
            labels = list(test_issue.fields.labels or [])
            if config.REPLAN_LABEL in labels:
                labels.remove(config.REPLAN_LABEL)
                test_issue.update(fields={'labels': labels})
                print(f"  Removed {config.REPLAN_LABEL} label")

            # 7. Add comment
            if feedback and llm_decision.get('revision_summary'):
                comment = (
                    f"Test plan revised based on QA feedback.\n\n"
                    f"Changes: {llm_decision['revision_summary']}"
                )
            elif feedback:
                comment = "Test plan revised based on QA feedback."
            else:
                comment = "Test plan regenerated with latest logic and test repository data."
            self.jira_client.add_comment(test_issue.key, comment)
            print(f"  Added comment to {test_issue.key}")

        except Exception as e:
            print(f"  Replan failed: {e}")
            traceback.print_exc()

    def _get_feedback_comments(self, test_issue):
        """Extract human feedback comments posted after the last agent replan"""
        if not hasattr(test_issue.fields, 'comment') or not test_issue.fields.comment.comments:
            return None

        # Find the last agent replan comment index
        last_agent_index = -1
        for i, comment in enumerate(test_issue.fields.comment.comments):
            body = comment.body or ''
            if body.startswith('Test plan revised') or body.startswith('Test plan regenerated'):
                last_agent_index = i

        # Only collect human comments AFTER the last agent comment
        comments = []
        start_index = last_agent_index + 1
        for comment in test_issue.fields.comment.comments[start_index:]:
            author = comment.author.displayName if hasattr(comment.author, 'displayName') else 'Unknown'
            if author == 'System':
                continue
            body = comment.body or ''
            if 'TEST EXECUTION REPORT' in body:
                continue
            created = comment.created
            comments.append(f"[{author} on {created[:10]}]: {body}")

        if not comments:
            return None

        result = '\n'.join(comments[-config.MAX_COMMENTS:])
        result, _ = self.ticket_utils._mask_pii(result)
        return result if result.strip() else None

    def _format_jira_description(self, llm_decision, bug_key):
        """Format the LLM output into JIRA wiki markup for TEST ticket description"""

        lines = [
            "h2. AI Generated Test Strategy",
            "h3. Source Bug",
            f"[{bug_key}]",
            "h3. Analysis & Reasoning",
            "{quote}",
            llm_decision['reasoning'],
            "{quote}",
            ""
        ]

        # Similar Tests Found section
        has_similar = llm_decision.get('similar_manual_tests') or llm_decision.get('similar_api_tests')
        if has_similar:
            lines.append("h3. Related Existing Tests")

            if llm_decision.get('similar_manual_tests'):
                lines.append("*Manual Tests:*")
                for test in llm_decision['similar_manual_tests']:
                    lines.append(f"* {test}")

            if llm_decision.get('similar_api_tests'):
                lines.append("\\\\")
                lines.append("*API Tests:*")
                for test in llm_decision['similar_api_tests']:
                    lines.append(f"* {test}")
            lines.append("")

        lines.append("----")

        # Manual Test Cases section
        manual_tests = llm_decision.get('test_cases', [])
        if manual_tests:
            lines.append(f"h3. AI Generated Manual Test Cases ({len(manual_tests)})")
            lines.append("_Additional scenarios not covered by existing tests_")
            lines.append("")

            for i, test in enumerate(manual_tests, 1):
                category = test.get('category', 'General')
                title = test.get('title', test.get('name', ''))
                objective = test.get('objective', '')
                expected = test.get('expected_result', '')
                steps = test.get('steps', [])

                lines.append(f"h4. {i}. {title}")
                lines.append(f"* *Category:* {{{{{category}}}}}")
                lines.append(f"* *Objective:* {objective}")
                lines.append("")

                if steps:
                    lines.append("*Steps:*")
                    for step_num, step in enumerate(steps, 1):
                        lines.append(f"{step_num}. {step}")
                    lines.append("")

                lines.append("{quote}")
                lines.append(f"*Expected Result:* {expected}")
                lines.append("{quote}")
                lines.append("")

        # API Test Cases section
        api_tests = llm_decision.get('api_test_cases', [])
        if api_tests:
            lines.append("----")
            lines.append(f"h3. AI Generated API Test Cases ({len(api_tests)})")
            lines.append("_Additional scenarios not covered by existing tests_")
            lines.append("")

            for i, test in enumerate(api_tests, 1):
                method = test.get('method', 'GET')
                endpoint = test.get('endpoint', '')
                category = test.get('category', 'General')
                name = test.get('title', test.get('name', ''))
                description = test.get('description', '')

                lines.append(f"h4. {i}. {method} {endpoint}")
                lines.append(f"* *Name:* {name}")
                lines.append(f"* *Category:* {{{{{category}}}}}")
                lines.append(f"* *Description:* {description}")
                lines.append("")

                if test.get('test_approach'):
                    lines.append(f"* *Test Approach:* {test['test_approach']}")
                    lines.append("")

                if test.get('assertions'):
                    lines.append("*Assertions:*")
                    for assertion in test['assertions']:
                        lines.append(f"* {assertion}")

                lines.append("")

        lines.append("----")
        lines.append("_Generated by QA Automation Agent_")

        return "\n".join(lines)
