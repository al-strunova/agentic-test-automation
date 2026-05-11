import re
import spacy
import config


class TicketUtils:
    def __init__(self):
        """Initialize with spaCy model for PII detection"""
        try:
            self.nlp = spacy.load("en_core_web_lg")
        except OSError:
            raise RuntimeError(
                "spaCy model not found. Please run: python -m spacy download en_core_web_sm"
            )

    def analyze_ticket(self, issue):
        """Extract all relevant info from JIRA ticket"""
        # Sanitize text (detect + mask PII in one step)
        summary, description, pii_types = self._sanitize_text(issue)
        original_summary = issue.fields.summary

        # Format linked issues nicely
        linked_issues = self._get_linked_issues(issue)
        linked_issues_text = ""
        if linked_issues:
            for link in linked_issues:
                linked_issues_text += f"{link['key']} ({link['type']}): {link['summary']}\n"

        # Get comments
        comments_text = self._get_comments(issue)

        return {
            # Issue object for later use
            'issue_object': issue,

            # Basic identification
            'key': issue.key,
            'summary': summary,
            'original_summary': original_summary,
            'description': description,
            'project': issue.fields.project.key,
            'project_name': issue.fields.project.name,
            'issue_type': issue.fields.issuetype.name,

            # Status & priority
            'status': issue.fields.status.name,
            'priority': issue.fields.priority.name if issue.fields.priority else 'None',

            # Scheduling
            'release': self._get_custom_field_value(issue, config.JIRA_CUSTOM_FIELDS.get('release', '')),
            'created': issue.fields.created,
            'updated': issue.fields.updated,

            # Categorization
            'components': [c.name for c in issue.fields.components] if hasattr(issue.fields, 'components') else '',
            'labels': issue.fields.labels if hasattr(issue.fields, 'labels') else '',

            # Reporter info
            'reporter_source': self._get_custom_field_value(issue, config.JIRA_CUSTOM_FIELDS.get('reporter_source', '')),
            'reporter_name': issue.fields.reporter.displayName if issue.fields.reporter else 'Unknown',

            # Relationships
            'linked_issues': linked_issues_text,
            'comments': comments_text,

            # PII
            'has_pii': len(pii_types) > 0,
            'pii_types': pii_types,
        }

    def _get_custom_field_value(self, issue, field_id):
        """Extract value from JIRA custom field (handles object/dict/string)"""
        if not field_id or not hasattr(issue.fields, field_id):
            return None

        field = getattr(issue.fields, field_id)
        if field is None:
            return None

        # Try common patterns
        if hasattr(field, 'value'):
            return field.value
        elif hasattr(field, 'name'):
            return field.name
        elif isinstance(field, dict):
            return field.get('value') or field.get('name')
        else:
            return str(field)

    def _sanitize_text(self, issue):
        """Detect and mask PII in summary + description"""
        summary = issue.fields.summary
        description = issue.fields.description or ''
        text = f"{summary}\n\n{description}"

        # Clean JIRA markdown links
        text = re.sub(r'\[([^\]]+)\|mailto:[^\]]+\]', r'\1', text)

        text, pii_found = self._mask_pii(text)

        parts = text.split('\n\n', 1)
        return parts[0], parts[1] if len(parts) > 1 else '', pii_found

    def _get_linked_issues(self, issue):
        """Extract linked issue keys with PII-masked summaries."""
        linked = []
        if hasattr(issue.fields, 'issuelinks'):
            for link in issue.fields.issuelinks:
                if hasattr(link, 'outwardIssue'):
                    masked, _ = self._mask_pii(link.outwardIssue.fields.summary or '')
                    linked.append({
                        'key': link.outwardIssue.key,
                        'type': link.type.outward,
                        'summary': masked
                    })
                if hasattr(link, 'inwardIssue'):
                    masked, _ = self._mask_pii(link.inwardIssue.fields.summary or '')
                    linked.append({
                        'key': link.inwardIssue.key,
                        'type': link.type.inward,
                        'summary': masked
                    })
        return linked

    def _get_comments(self, issue):
        """Extract comments from JIRA ticket"""
        if not hasattr(issue.fields, 'comment') or not issue.fields.comment.comments:
            return ''

        comments = []
        for comment in issue.fields.comment.comments:
            author = comment.author.displayName if hasattr(comment.author, 'displayName') else 'Unknown'
            # Skip system comments
            if author == 'System':
                continue
            body = comment.body or ''
            # Skip execution report comments
            if 'TEST EXECUTION REPORT' in body:
                continue
            created = comment.created
            comments.append(f"[{author} on {created[:10]}]: {body}")

        # Return last N comments
        max_comments = config.MAX_COMMENTS
        recent_comments = comments[-max_comments:] if len(comments) > max_comments else comments

        # Mask PII once on combined text
        result = '\n'.join(recent_comments)
        result, _ = self._mask_pii(result)

        return result

    def _mask_pii(self, text):
        """Full PII masking: tenant IDs, emails, phones, accounts, names"""
        pii_found = []

        # Tenant IDs (before other PII to avoid interference)
        text, tenant_masked = self._mask_tenant_ids(text)
        if tenant_masked:
            pii_found.append('TENANT_ID')

        # Emails (before names to avoid partial masking)
        if re.search(r'\b[\w\.-]+@[\w\.-]+\.\w{2,}\b', text):
            text = re.sub(r'\b[\w\.-]+@[\w\.-]+\.\w{2,}\b', '[EMAIL]', text)
            pii_found.append('EMAIL')

        # Phones
        phone_pattern = r'\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b|\b\d{10}\b'
        if re.search(phone_pattern, text):
            text = re.sub(phone_pattern, '[PHONE]', text)
            pii_found.append('PHONE')

        # Accounts
        if re.search(r'\b(?:acct|account|acc)[\s#:]*\d{6,}\b', text, re.IGNORECASE):
            text = re.sub(r'\b(?:acct|account|acc)[\s#:]*\d{6,}\b', 'account [ACCOUNT]', text, flags=re.IGNORECASE)
            pii_found.append('ACCOUNT')

        # Names (last — after other patterns)
        doc = self.nlp(text)
        for ent in sorted(doc.ents, key=lambda e: len(e.text), reverse=True):
            if ent.label_ == "PERSON":
                text = text.replace(ent.text, "[NAME]")
                pii_found.append('NAME')

        return text, list(set(pii_found))

    def _mask_tenant_ids(self, text):
        """Mask tenant IDs: keyword-based, config list, and range detection"""
        masked = False

        # === PROTECT content that shouldn't be scanned ===
        protected = {}
        counter = 0

        def protect(match):
            nonlocal counter
            key = f'__PROT_{counter}__'
            protected[key] = match.group(0)
            counter += 1
            return key

        text = re.sub(r'![^!\n]+!', protect, text)  # JIRA images
        text = re.sub(r'\[~accountid:[^\]]+\]', protect, text)  # JIRA user mentions
        text = re.sub(r'https?://\S+', protect, text)  # URLs
        text = re.sub(r'\d{1,2}/\d{1,2}/\d{4}', protect, text)  # Dates MM/DD/YYYY
        text = re.sub(r'\d{4}-\d{2}-\d{2}(?:T[\d:.]+)?', protect, text)  # Dates YYYY-MM-DD

        # === LAYER 1: Keyword-based ===
        def mask_keyword_match(match):
            nonlocal masked
            masked = True
            return match.group(0).replace(match.group(1), '[TENANT_ID]')

        text = re.sub(
            r'(?:tenant\s*(?:id)?\s*|tid)\s*[:=]?\s*(\d+)',
            mask_keyword_match,
            text,
            flags=re.IGNORECASE
        )

        # === LAYER 2: Config list + Range ===
        tenant_id_set = set(config.TENANT_ID_MASK_LIST)

        def mask_if_tenant(match):
            nonlocal masked
            num = int(match.group(0))

            # Skip if near a metric keyword (not a tenant ID)
            prefix = text[max(0, match.start() - 20):match.start()].lower()
            if any(kw in prefix for kw in config.TENANT_ID_METRIC_KEYWORDS):
                return match.group(0)

            if num in tenant_id_set:
                masked = True
                return '[TENANT_ID]'
            for low, high in config.TENANT_ID_MASK_RANGES:
                if low <= num <= high:
                    masked = True
                    return '[TENANT_ID]'
            return match.group(0)

        text = re.sub(r'(?<![_\w])\d{3,10}(?![A-Za-z])', mask_if_tenant, text)

        # === RESTORE protected content ===
        for key, value in protected.items():
            text = text.replace(key, value)

        return text, masked

    def get_linked_non_test_ticket(self, jira_client, test_issue):
        """Find the source ticket (bug/customer ticket) linked to a TEST ticket"""
        if not hasattr(test_issue.fields, 'issuelinks'):
            return None

        for link in test_issue.fields.issuelinks:
            linked = getattr(link, 'outwardIssue', None) or getattr(link, 'inwardIssue', None)
            if not linked:
                continue

            full_issue = jira_client.issue(linked.key)
            if full_issue.fields.issuetype.name == config.TEST_ISSUE_TYPE:
                continue

            return full_issue

        return None