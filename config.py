import os
from dotenv import load_dotenv
# Load environment variables from .env file
load_dotenv()

# ========== JIRA Connection (from .env file) ==========
JIRA_SERVER = os.getenv("JIRA_SERVER")
JIRA_EMAIL = os.getenv("JIRA_EMAIL")
JIRA_TOKEN = os.getenv("JIRA_TOKEN")
if not all([JIRA_SERVER, JIRA_EMAIL, JIRA_TOKEN]):
    raise ValueError("Missing JIRA credentials in .env file")

# ========== GEMINI Connection (from .env file) ==========
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-3.1-pro-preview"
if not all([GEMINI_API_KEY, GEMINI_MODEL]):
    raise ValueError("Missing Gemini credentials in .env file")

# ========== LLM Provider ==========
LLM_PROVIDER = "gemini"  # gemini | openai | anthropic
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = "gpt-4o"
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
ANTHROPIC_MAX_TOKENS = 8096
LLM_VALIDATION_TIMEOUT = 60  # seconds
LLM_VALIDATION_MAX_BODY_CHARS = 15000  # characters
LLM_VALIDATION_MAX_RETRIES = 3
EXEC_PLAN_MAX_TOOL_CALLS = 10
PLAN_MAX_TOOL_CALLS = 8  # Max tool calls for test planning agent (search_similar_tests + search_postman_tests)

# ========== OUTPUT SETTINGS ==========
RESPONSE_PREVIEW_LENGTH = 1500
RESPONSE_BODY_MAX_LENGTH = 100000  # Max response body for LLM validation

# ========== ZEPHYR Connection (from .env file) ==========
ZEPHYR_BASE_URL = os.getenv("ZEPHYR_BASE_URL", "https://prod-api.zephyr4jiracloud.com/connect")
ZEPHYR_API_KEY = os.getenv("ZEPHYR_API_KEY")
ZEPHYR_SECRET_KEY = os.getenv("ZEPHYR_SECRET_KEY")
ZEPHYR_ACCOUNT_ID = os.getenv("ZEPHYR_ACCOUNT_ID")
if not all([ZEPHYR_API_KEY, ZEPHYR_SECRET_KEY, ZEPHYR_ACCOUNT_ID]):
    print("[WARNING] Zephyr credentials not found in .env - test repository sync will be disabled")

# ========== POSTMAN Connection (from .env file) ==========
POSTMAN_API_KEY = os.getenv("POSTMAN_API_KEY")
POSTMAN_WORKSPACE_ID = os.getenv("POSTMAN_WORKSPACE_ID")
POSTMAN_BASE_URL = "https://api.getpostman.com"
POSTMAN_COLLECTION_CACHE_FILE = "data/postman_collections_list.json"
POSTMAN_COLLECTION_REFRESH_HOURS = 720  # Monthly (30 days)
POSTMAN_COLLECTION_OUTPUT_DIR = "data/postman_collections"
PROJECT_POSTMAN_CONFIG = {
    # Map JIRA project keys to Postman collections and environments
    # Format: "PROJECT_KEY": {"collection-name": "environment_name"}
    "PROJ": {
        "my-api-collection": "local_environment",
    },
}

# ========== POLL SETTINGS ==========
POLL_INTERVAL = 30  # seconds between polls
MAX_RESULTS = 50  # max tickets per poll (JIRA API limit is 100)

# ========== JIRA SETTINGS ==========
MAX_COMMENTS = 10  # Return last comments
JIRA_CUSTOM_FIELDS = {
    "release": "customfield_10401",           # Release/fix version field
    "reporter_source": "customfield_13563",   # Reporter source field
}
PROCESSED_LABEL = "qa-ai-processed"
API_TEST_LABEL = "qa-ai-api"
API_EXECUTED_LABEL = "qa-ai-executed"
API_EXEC_FAILED_LABEL = "qa-ai-exec-failed"
API_EXEC_PARTIAL_LABEL = "qa-ai-exec-partial"
REPLAN_LABEL = "qa-ai-replan"
PLAN_JQL = """
    project IN (PROJ)
    AND issuetype IN (Bug, Story)
    AND statusCategory != Done
    AND (labels is EMPTY OR labels not in (qa-ai-processed))
    ORDER BY created ASC
"""
API_EXEC_JQL = """
    project IN (PROJ) AND issuetype != Test
    AND labels = qa-ai-api
    AND labels not in (qa-ai-exec-failed, qa-ai-exec-partial, qa-ai-executed)
    ORDER BY created DESC
"""
REPLAN_JQL = """
    issuetype = Test
    AND labels = "qa-ai-replan"
    ORDER BY updated DESC
"""

# ========== PII MASKING ==========
TENANT_ID_MASK_LIST = []  # Add specific tenant IDs to always mask, e.g. [101, 202, 303]
TENANT_ID_MASK_RANGES = [
    # Add numeric ranges to mask, e.g. (1000, 9999)
]
TENANT_ID_METRIC_KEYWORDS = ['total', 'count', 'failed', 'passed', 'score', 'hours', 'minutes', 'seconds', 'days', 'items', 'results', 'records', 'rows']

# ========== TEST REPOSITORY SYNC ==========
PROJECTS = ["PROJ"]  # JIRA project keys to sync test cases from
TEST_ISSUE_TYPE = "Test"
TEST_SYNC_BATCH_SIZE = 100  # JIRA max is 100
TEST_SYNC_INTERVAL_HOURS = 24  # How often to sync test repository
RESYNC_EVERY_N_TICKETS = 5  # Re-sync test repository after every N tickets processed
MANUAL_TEST_SYNC_STATE_FILE = "data/manual_test_sync.json"

# ========== VECTOR DATABASE ==========
VECTOR_DB_PATH = "data/vector_db"
MANUAL_TEST_COLLECTION = "manual_test_cases"  # Zephyr/JIRA Test issues
API_TEST_COLLECTION = "api_tests"        # Postman collections (future)
UI_TEST_COLLECTION = "ui_tests"          # Cucumber scenarios (future)
VECTOR_SEARCH_TOP_K = 10
VECTOR_SEARCH_API_TOP_K = 20
VECTOR_SEARCH_SIMILARITY_THRESHOLD = 1.2

# ========== GITHUB==========
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GITHUB_API_REPO_OWNER = os.getenv("GITHUB_API_REPO_OWNER")
GITHUB_API_REPO_NAME = os.getenv("GITHUB_API_REPO_NAME", "api-tests")
GITHUB_API_BRANCH = os.getenv("GITHUB_API_BRANCH", "main")

# ========== MCP Server Configurations ==========
MCP_MAX_OUTPUT_CHARS = 50_000

MCP_SERVERS = {
    "github": {
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-github"],
        "env_vars": {
            "GITHUB_PERSONAL_ACCESS_TOKEN": os.getenv("GITHUB_TOKEN"),
            "GITHUB_TOOLSETS": "repos",
        },
        "allowed_tools": [
            "get_file_contents",
            "list_pull_requests",
            "get_pull_request",
            "list_branches",
            "list_commits",
            "search_code",
        ],
        "max_output_chars": MCP_MAX_OUTPUT_CHARS,
    },
    # Future servers:
}

# ========== AGENT 2 Configurations ==========
EXEC_PLAN_MAX_RETRIES = 3


def build_jql(mode="plan"):
    """Build JQL query based on mode"""
    if mode == "api":
        jql = API_EXEC_JQL
    elif mode == "replan":
        jql = REPLAN_JQL
    else:
        jql = PLAN_JQL
    return jql.strip().replace('\n', ' ').replace('  ', ' ')


# ========== Local Overrides (gitignored) ==========
# To customize settings for your environment, create config_local.py
# and override any variables defined above.
try:
    from config_local import *
except ImportError:
    pass