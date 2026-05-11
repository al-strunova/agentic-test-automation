"""
Output sanitization for untrusted content reaching logs, LLM prompts, or JIRA.

Use redact_secrets() before posting any captured HTTP body, response, or header
value to JIRA or to stdout, since real API responses commonly contain bearer
tokens, JWTs, API keys, or other secrets in their payloads.
"""

import re


SECRET_PATTERNS = {
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "github_pat": re.compile(r"\bghp_[A-Za-z0-9]{36}\b"),
    "github_fine": re.compile(r"\bgithub_pat_[A-Za-z0-9_]{82}\b"),
    "anthropic_key": re.compile(r"\bsk-ant-[A-Za-z0-9_-]+\b"),
    "openai_key": re.compile(r"\bsk-[A-Za-z0-9]{32,}\b"),
    "slack_token": re.compile(r"\bxox[bp]-[A-Za-z0-9-]+\b"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b"),
    "bearer_header": re.compile(
        r"(?i)(authorization|bearer)\s*[:=]\s*['\"]?[A-Za-z0-9._\-+/=]{20,}['\"]?"
    ),
    "private_key": re.compile(r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}


def redact_secrets(text):
    """Replace common secret formats with [REDACTED:<type>] markers.

    Idempotent and safe to call on any string. Returns the input unchanged
    if it's None or empty. Non-string inputs are coerced via str().
    """
    if not text:
        return text
    if not isinstance(text, str):
        text = str(text)
    for label, pat in SECRET_PATTERNS.items():
        text = pat.sub(f"[REDACTED:{label}]", text)
    return text