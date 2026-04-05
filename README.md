# Multi-Agent QA Automation System

AI-powered system that automatically generates and executes test cases from JIRA tickets. It monitors JIRA for new bugs and customer tickets, generates both manual and API test plans using LLM orchestration with RAG pipelines, and executes API tests via Newman (Postman CLI).

Supports multiple LLM providers: **Google Gemini**, **OpenAI**, and **Anthropic Claude**.

## Architecture

The system runs two independent agents:

```
┌─────────────────┐     ┌─────────────────┐     ┌──────────────┐
│   JIRA Ticket   │────▶│ Planning Agent  │────▶│  Test Plan   │
│   (Bug/Story)   │     │   (Agent 1)     │     │  (JIRA Issue)│
└─────────────────┘     └─────────────────┘     └────────┬─────┘
                                                         │
                                          (runs separately when ready)
                                                         │
                                                         ▼
┌─────────────────┐     ┌─────────────────┐     ┌───────────────────────┐
│  Test Results   │◀────│ Execution Agent │◀────│JIRA Ticket + Test Plan│
│   (Comment)     │     │   (Agent 2)     │     │   Postman collection  │
└─────────────────┘     └─────────────────┘     └───────────────────────┘
```

**Agent 1 (Planning)** analyzes incoming tickets, searches for existing tests via ChromaDB vector embeddings to avoid duplication, generates manual + API test cases using LLM function calling, validates the strategy through a judge LLM call, and creates a linked Test Plan ticket in JIRA. QA engineers can trigger replans by adding a label and posting feedback comments.

**Agent 2 (Execution)** reads the Test Plan, loads pre-synced Postman collection data in a minimal skeleton format to reduce token usage, and uses LLM function calling to generate an execution plan. The LLM maps test cases to existing Postman requests, resolves variable dependencies recursively using pre-computed `uses`/`sets` metadata, and can fetch full request bodies on-demand via tool calls when building overrides. The plan goes through multi-stage validation (unresolved variable detection and a judge LLM call for custom requests) with up to 3 retries, each including specific failure context. Once validated, the plan is executed via Newman with hybrid assertion validation: deterministic checks run in Newman, while semantic assertions are validated by the LLM against actual response bodies. Results are posted back to JIRA with a detailed execution report.

### Key Components

- **LLM Provider Abstraction** - Pluggable provider interface supporting Gemini, OpenAI, and Claude with native SDK calls and function calling
- **RAG Pipeline** - ChromaDB vector store with 20,000+ indexed test cases for semantic search across existing manual and API tests
- **PII Masking** - spaCy NER-based detection and masking of names, emails, phones, account numbers, and tenant IDs before sending to LLM
- **Judge Validation** - Secondary LLM call evaluates generated strategies for coverage completeness, duplication, and override correctness
- **Human-in-the-Loop Replan** - QA engineers trigger test plan revisions via JIRA labels, with feedback comments guiding the regeneration
- **Domain Context Injection** - Per-collection markdown files provide collection-specific rules to the execution agent without code changes
- **Hybrid Assertion Validation** - Deterministic assertions run in Newman, semantic assertions validated by LLM against actual response bodies
- **Cost Tracking** - Per-operation token tracking (planning, judge, assertion, revision) enabling cost monitoring per ticket

### Results & Impact

- **1,000+ test plans** generated in production across multiple JIRA projects
- **20,000+ test cases** indexed in ChromaDB for semantic deduplication search at time of writing, grows as new tests are synced
- **Per-operation token tracking** across planning, judge validation, assertion validation, and revision, enabling cost monitoring per ticket

### Design Details

#### Human-in-the-Loop Replan

QA engineers can request a test plan revision by adding the `qa-ai-replan` label to a Test Plan ticket. Agent 1 detects this label during polling and triggers a replan. If the engineer has posted comments on the ticket, those comments are used as feedback to guide the revision. If no comments are present, the agent regenerates the plan using the latest logic and test repository data. After replanning, the label is removed automatically.

#### Domain Context Injection

Per-collection markdown files can be placed in `domain_context/{collection-name}.md` to provide collection-specific rules and context to Agent 2. These are injected into the planning prompt and allow you to encode domain knowledge (e.g., "always run authentication setup before API calls in this collection") without modifying the agent code.

#### Hybrid Assertion Validation

Test assertions are split into two categories:
- **Deterministic** - Standard Postman test scripts (status codes, field existence, exact value matches) executed by Newman directly
- **Semantic** - Natural language assertions (e.g., "response contains a valid credential object", "error message indicates invalid input") validated by the LLM against the actual response body

This split keeps deterministic checks fast and reliable while allowing the LLM to validate complex business logic that would be difficult to express as traditional assertions.

#### Two-Pass Token Optimization (Agent 2)

Agent 2 uses a skeleton-first approach to minimize token usage. Instead of sending full Postman collection JSON (which can be potentially very large), it pre-computes a minimal request format containing only the fields the LLM needs for planning: name, UID, endpoint, folder path, and dependency metadata (`uses`/`sets`). Full request bodies are only fetched on-demand via the `get_request_body` tool when the LLM needs to create an override.

#### Pre-Computed Dependency Metadata

During Postman collection sync, each request is analyzed to extract:
- `variables_used` - environment/collection variables the request depends on
- `variables_set` - variables the request's test scripts create for downstream requests

The LLM uses these `uses`/`sets` fields to resolve dependencies recursively: if a test request needs variable X, it finds the setup request that sets X, checks if that setup request needs variable Y, and chains backwards until all dependencies are satisfied. For example, a credential test might need `tenantID` so the LLM finds "Get Tenant" which sets `tenantID` but requires `authToken`, then finds "Authenticate" which sets `authToken` from environment variables, and orders the full chain as setup steps.

#### Partial Execution Status

Execution results use a three-tier status system:
- **`passed_full`** - All test steps executed and passed
- **`passed_partial`** - All executed tests passed, but some test cases from the strategy were skipped (no matching Postman request found)
- **`failed`** - One or more test steps failed, or test steps were not executed

Teardown failures are logged as warnings but do not affect the overall status, since cleanup failures don't invalidate test results.

#### Cost Tracking

Token usage is tracked per operation type (planning, judge validation, assertion validation, revision) enabling cost monitoring per ticket. Actual costs depend on your LLM provider, model choice, and collection size.

## Project Structure

```
├── agents/                          # Agent logic
│   ├── test_planning_agent.py       # Agent 1: LLM-based test strategy generation
│   ├── test_planning_agent_tools.py # Agent 1: tool schemas (search_similar_tests, search_postman_tests)
│   ├── test_planner.py              # Agent 1: orchestrator (JIRA ticket > Test Plan creation)
│   ├── api_execution_agent.py       # Agent 2: plan generation, Newman execution, LLM validation
│   ├── api_execution_agent_tools.py # Agent 2: tool schemas (get_request_body)
│   ├── api_executor.py              # Agent 2: orchestrator (Test Plan > execution results)
│   └── prompts.py                   # Prompt templates for test strategy generation
│
├── clients/                         # External service clients
│   ├── llm_client.py                # LLM provider interface, factory, and exceptions
│   ├── gemini_provider.py           # Google Gemini provider implementation
│   ├── openai_provider.py           # OpenAI provider implementation
│   ├── anthropic_provider.py        # Anthropic Claude provider implementation
│   ├── postman_client.py            # Postman API client (collections, environments)
│   ├── zephyr_client.py             # Zephyr API client (test steps)
│   └── mcp_bridge.py                # MCP server bridge for LLM tool integration
│
├── sync/                            # Data synchronization and retrieval
│   ├── vector_store.py              # ChromaDB interface (store + semantic search)
│   ├── postman_sync.py              # Postman collection sync (fetch, parse, cache locally)
│   └── sync_test_repository.py      # JIRA test case sync to vector DB
│
├── utils/                           # Shared utilities
│   ├── ticket_utils.py              # JIRA ticket analysis + PII masking (spaCy)
│   └── llm_utils.py                 # Token usage tracking
│
├── data/                            # Runtime data (gitignored)
│   ├── vector_db/                   # ChromaDB persistent storage
│   ├── postman_collections/         # Cached Postman collections + environments
│   └── newman_runs/                 # Temporary Newman execution files
│
├── main.py                          # Entry point
├── jira_poller.py                   # JIRA polling loop, sync scheduling, worker management
├── config.py                        # All configuration settings
└── config_local.py                  # Local overrides (gitignored, optional)
```

## Setup

### Prerequisites

- Python 3.9+
- Node.js 18+ (for Newman)

### Installation

```bash
git clone https://github.com/al-strunova/agentic-test-automation.git
cd agentic-test-automation

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

# spaCy NLP model (required for PII detection)
python -m spacy download en_core_web_lg

# Newman (Postman CLI runner)
npm install -g newman
```

### Environment Variables

Copy the template and fill in your values:

```bash
cp .env.template .env
```

See `.env.template` for all available settings. At minimum you need:
- JIRA credentials (`JIRA_SERVER`, `JIRA_EMAIL`, `JIRA_TOKEN`)
- An LLM API key (Gemini by default: `GEMINI_API_KEY`)
- Postman credentials (`POSTMAN_API_KEY`, `POSTMAN_WORKSPACE_ID`)

### LLM Provider Configuration

The LLM provider is set in `config.py` (default: `gemini`). Override it in `config_local.py` to switch providers. Only API keys go in `.env` since they are secrets.

```python
# config_local.py
LLM_PROVIDER = "openai"  # gemini | openai | anthropic
OPENAI_MODEL = "gpt-4o"
```

```ini
# .env
OPENAI_API_KEY="your-key"
```

### Local Configuration

To override default settings (JQL queries, project mappings, etc.) without modifying tracked files, create `config_local.py` (gitignored):

```python
# config_local.py (gitignored)
PROJECTS = ["MYPROJ", "OTHER"]

PLAN_JQL = """
    project IN (MYPROJ, OTHER)
    AND issuetype = Bug
    AND statusCategory != Done
    ORDER BY created ASC
"""

PROJECT_POSTMAN_CONFIG = {
    "MYPROJ": {
        "my-api-collection": "local_environment",
    },
}
```

## Running

```bash
# Agent 1: Generate test plans (process once and stop)
python main.py plan once

# Agent 1: Generate test plans (poll continuously)
python main.py plan poll

# Agent 1: Force full test repository sync before processing
python main.py plan once --full-sync

# Agent 2: Execute API tests (process once and stop)
python main.py api once

# Agent 2: Execute API tests (poll continuously)
python main.py api poll
```

**Modes:**
- `plan` - runs Agent 1 (test planning)
- `api` - runs Agent 2 (API execution)

**Run modes:**
- `once` - process matching tickets once, then exit
- `poll` - continuously poll JIRA every 30 seconds

**Flags:**
- `--full-sync` / `-f` - force full resync of test repository on startup

## Configuration

All settings are in `config.py`. Key settings you may want to customize (via `config_local.py`):

### JQL Queries

Control which JIRA tickets each agent picks up:

```python
# Agent 1: Which tickets to generate test plans for
PLAN_JQL = """
    project IN (PROJ)
    AND issuetype IN (Bug, Story)
    AND statusCategory != Done
    AND (labels is EMPTY OR labels not in (qa-ai-processed))
    ORDER BY created ASC
"""

# Agent 2: Which tickets to execute API tests for
API_EXEC_JQL = """
    project IN (PROJ) AND issuetype != Test
    AND labels = qa-ai-api
    AND labels not in (qa-ai-exec-failed, qa-ai-exec-partial, qa-ai-executed)
    ORDER BY created DESC
"""
```

### Project-to-Collection Mapping

Maps JIRA projects to their Postman collections and environments:

```python
PROJECT_POSTMAN_CONFIG = {
    "PROJ": {
        "my-api-collection": "local_environment",
    },
}
# Format: "project_key": {"collection_name": "environment_name"}
```

### Vector Search Tuning

```python
VECTOR_SEARCH_TOP_K = 10          # Max manual test results returned
VECTOR_SEARCH_API_TOP_K = 20      # Max API test results returned
VECTOR_SEARCH_SIMILARITY_THRESHOLD = 1.2  # Max distance (lower = stricter)
```

Distance interpretation:
- `< 0.5` - very similar (likely covers the same scenario)
- `0.5 - 1.0` - related (partial coverage)
- `1.0 - 1.2` - loosely related
- `> 1.2` - filtered out

## How It Works

### Agent 1: Test Planning

1. **Polls JIRA** for tickets matching `PLAN_JQL`
2. **Analyzes the ticket** - extracts summary, description, components, linked issues, comments
3. **Masks PII** - detects and replaces names (spaCy NER), emails, phones, account numbers, tenant IDs
4. **Sends to LLM** with function calling enabled. The LLM:
   - Determines test type (`api` or `manual_only`)
   - Calls `search_similar_tests` to find existing manual tests in ChromaDB
   - Calls `search_postman_tests` to find existing API tests
   - Generates test cases that cover gaps not handled by existing tests
5. **Judge validates** the strategy for coverage completeness and duplication
6. **Creates a Test Plan ticket** in JIRA with the generated strategy (manual + API test cases)
7. **Links** the Test Plan to the source ticket and adds tracking labels

### Agent 2: API Execution

1. **Polls JIRA** for tickets with `qa-ai-api` label
2. **Finds the linked Test Plan** and loads its content (description + comments)
3. **Loads Postman collection data** from local cache in a minimal skeleton format containing only request name, UID, endpoint, folder path, and pre-computed dependency metadata (`uses`/`sets`) to minimize token usage
4. **Generates execution plan** via LLM with function calling:
   - Maps test cases from the strategy to existing Postman requests
   - Resolves variable dependencies recursively using `uses`/`sets` metadata, chaining setup requests until all required variables are satisfied
   - Fetches full request bodies on-demand via the `get_request_body` tool when building overrides or new requests
   - Injects domain context from per-collection markdown files (`domain_context/{collection}.md`)
   - Orders steps: global setup > feature setup > test > state verification > teardown
5. **Validates the plan** through multi-stage checks:
   - Detects unresolved variables that no setup step provides
   - Runs a judge LLM call to validate custom requests (overrides and new requests) for structural correctness
   - Retries up to 3 times on failure, each retry includes specific failure context (unresolved variable names, judge feedback, parse errors) from the previous attempt
6. **Executes via Newman** - builds a combined Postman collection from the plan and runs it in a single Newman call with environment variables persisting across steps
7. **Validates assertions** using a hybrid approach:
   - **Deterministic**: Built-in Postman test scripts (status codes, field checks) executed by Newman
   - **Semantic**: Natural language assertions validated by the LLM against the actual response body, with timeout protection
8. **Posts execution report** as a formatted comment on the Test Plan ticket
9. **Labels tickets** with execution status (`qa-ai-executed`, `qa-ai-exec-partial`, `qa-ai-exec-failed`)
