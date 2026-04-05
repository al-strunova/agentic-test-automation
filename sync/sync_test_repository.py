from jira import JIRA
import config
from datetime import datetime


class TestRepositorySync:
    def __init__(self, jira_client=None):
        """Initialize test repository sync"""
        if jira_client:
            # Reuse from poller
            self.jira = jira_client
        else:
            # Create new JIRA connection
            self.jira = JIRA(
                server=config.JIRA_SERVER,
                basic_auth=(config.JIRA_EMAIL, config.JIRA_TOKEN)
            )

    def _build_project_filter(self, projects):
        """Build JQL project filter clause"""
        if len(projects) == 1:
            return f'project = {projects[0]}'
        projects_str = ', '.join(projects)
        return f'project in ({projects_str})'

    def fetch_all_test_cases(self, projects=config.PROJECTS, batch_size=config.TEST_SYNC_BATCH_SIZE):
        """
        Fetch all test cases from JIRA

        Args:
            projects: List of project keys (defaults to config.PROJECTS)
            batch_size: Number of issues to fetch per request (defaults to config)

        Returns:
            List of test case dictionaries
        """

        # Build JQL query
        jql_parts = [
            f'issuetype = "{config.TEST_ISSUE_TYPE}"',
            'status != "Obsolete"',
            self._build_project_filter(projects)
        ]

        jql = ' AND '.join(jql_parts) + ' ORDER BY created DESC'

        print(f" Query: {jql}")

        # Fetch with pagination
        test_cases = []

        try:

            # Use enhanced_search_issues with pagination
            next_token = None
            total_fetched = 0

            while True:
                result = self.jira.enhanced_search_issues(
                    jql_str=jql,
                    nextPageToken=next_token,
                    maxResults=batch_size,
                    fields=['summary', 'description', 'labels', 'project', 'components', 'created', 'updated',
                            'comment']
                )

                # result is a ResultList[Issue]
                if not result:
                    break

                # Process batch
                batch_count = 0
                for issue in result:
                    test_case = self._extract_test_case_data(issue)
                    test_cases.append(test_case)
                    batch_count += 1

                total_fetched += batch_count

                # Check if there's a next page
                # The ResultList should have attributes for pagination
                if hasattr(result, 'nextPageToken') and result.nextPageToken:
                    next_token = result.nextPageToken
                else:
                    # No more pages
                    break

        except Exception as e:
            print(f" Fetch error: {e}")
            import traceback
            traceback.print_exc()

        print(f"\nFetched {len(test_cases)} test cases")
        return test_cases

    def _extract_test_case_data(self, issue):
        """
        Extract relevant data from JIRA test issue

        Args:
            issue: JIRA issue object

        Returns:
            Dictionary with test case data
        """
        # Extract comments (excluding execution reports)
        comments_text = ''
        if hasattr(issue.fields, 'comment') and issue.fields.comment.comments:
            comments = []
            for c in issue.fields.comment.comments[-config.MAX_COMMENTS:]:
                body = c.body or ''
                if 'TEST EXECUTION REPORT' in body:
                    continue
                comments.append(body)
            comments_text = '\n'.join(comments)
        return {
            'key': issue.key,
            'id': issue.id,
            'title': issue.fields.summary,
            'description': issue.fields.description or '',
            'project': issue.fields.project.key,
            'project_id': issue.fields.project.id,
            'components': [c.name for c in issue.fields.components] if hasattr(issue.fields, 'components') else [],
            'labels': issue.fields.labels if hasattr(issue.fields, 'labels') else [],
            'created': issue.fields.created,
            'updated': issue.fields.updated,
            'comments': comments_text
        }

    def fetch_test_cases_since(self, since_datetime, projects=config.PROJECTS):
        """Fetch test cases updated since given datetime, plus obsolete keys to remove"""

        since_str = since_datetime.strftime('%Y-%m-%d %H:%M')
        project_filter = self._build_project_filter(projects)

        # Active tests updated since last sync
        active_jql = ' AND '.join([
            f'issuetype = "{config.TEST_ISSUE_TYPE}"',
            f'updated >= "{since_str}"',
            'status != "Obsolete"',
            project_filter
        ]) + ' ORDER BY updated ASC'

        print(f"  Incremental query: {active_jql}")

        test_cases = []
        try:
            result = self.jira.search_issues(
                active_jql,
                maxResults=100,
                fields='summary,description,labels,project,components,created,updated'
            )
            for issue in result:
                test_cases.append(self._extract_test_case_data(issue))
        except Exception as e:
            print(f"  Incremental fetch error: {e}")

        # Tests that became obsolete since last sync
        obsolete_jql = ' AND '.join([
            f'issuetype = "{config.TEST_ISSUE_TYPE}"',
            f'updated >= "{since_str}"',
            'status = "Obsolete"',
            project_filter
        ])

        print(f"  Obsolete query: {obsolete_jql}")

        obsolete_keys = []
        try:
            result = self.jira.search_issues(
                obsolete_jql,
                maxResults=100,
                fields='key'
            )
            obsolete_keys = [issue.key for issue in result]
        except Exception as e:
            print(f"  Obsolete fetch error: {e}")

        return test_cases, obsolete_keys
