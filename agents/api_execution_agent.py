# api_execution_agent.py
import asyncio
import json
import re
import subprocess
import time
import uuid
import os
from typing import Dict, Any, Optional, List
from datetime import datetime
from .api_execution_agent_tools import TOOL_DEFINITIONS


import config

from clients import create_provider, LLMRateLimitError
from utils import TokenTracker, redact_secrets


# Keys excluded from the LLM-bound ticket context.
# - issue_object: the JIRA SDK object, not serializable for the prompt.
# - original_summary: unmasked copy of the JIRA summary, kept in ticket_context for
#   building the JIRA test-plan title but never sent to the LLM (summary already
#   contains the PII-masked version).
_EXCLUDED_FOR_LLM = {'issue_object', 'original_summary'}


class ApiExecutionAgent:
    """
    Executes API test strategies using Newman (Postman CLI).

    Flow:
    1. Load pre-built collection data (requests.json + environment.json + collection.json)
    2. LLM generates execution plan (with retry for unresolved variables)
    3. Execute step-by-step via Newman
    4. Validate assertions (Newman for existing, LLM for additional/new)
    5. Return results
    """

    def __init__(self):
        """Initialize LLM provider"""
        self.provider = create_provider()
        self.token_tracker = TokenTracker()
        print(f"[TestExecutionAgent] Initialized with {config.LLM_PROVIDER}:{config.GEMINI_MODEL if config.LLM_PROVIDER == 'gemini' else config.OPENAI_MODEL if config.LLM_PROVIDER == 'openai' else config.ANTHROPIC_MODEL}")

    async def execute_strategy(
            self,
            test_strategy: str,
            ticket_context: Dict[str, Any],
            collection_names: List[str]
    ) -> Dict[str, Any]:
        """
        Execute test strategy using pre-built collection data.

        Args:
            test_strategy: Test strategy text (wiki markup from Test Plan ticket)
            ticket_context: JIRA ticket info
            collection_names: List of collection folder names in data/postman_collections/

        Returns:
            Execution results with pass/fail status
        """
        start_time = time.time()

        print(f"\n{'=' * 70}")
        print("TEST EXECUTION AGENT")
        print(f"{'=' * 70}")
        print(f"  Ticket: {ticket_context.get('key', 'Unknown')}")
        print(f"  Collections: {collection_names}")

        # Phase 1: Load and merge collection data
        print(f"\n{'=' * 70}")
        print("PHASE 1: LOADING DATA")
        print(f"{'=' * 70}")

        # Reset tracker for each execution
        self.token_tracker = TokenTracker()

        merged_data = self._load_and_merge_collections(collection_names)
        if not merged_data:
            return {'status': 'error', 'error': 'Failed to load collection data'}

        requests_data = merged_data['requests_data']
        env_data = merged_data['env_data']
        full_collections = merged_data['full_collections']

        print(f"  Total: {len(requests_data.get('requests', []))} requests merged")

        # Phase 2: Generate plan with retry
        print(f"\n{'=' * 70}")
        print("PHASE 2: PLANNING")
        print(f"{'=' * 70}")

        planning_start = time.time()
        plan = await self._generate_plan(test_strategy, ticket_context, requests_data, env_data, full_collections, collection_names)
        planning_duration_s = time.time() - planning_start

        if not plan:
            return {'status': 'error', 'error': 'Plan generation failed'}

        # Check if plan failed validation (unresolved variables or judge rejection)
        if plan.get('_planning_failed'):
            print(f"  Planning failed: {plan.get('_failure_reason')}")
            report = self._format_planning_failure_report(
                plan, ticket_context.get('key'), collection_names, planning_duration_s
            )
            print(f"\n{report}")
            return {
                'status': 'error',
                'error': plan['_failure_reason'],
                'report': report,
                'token_usage': self.token_tracker.summary(),
                'wall_time_s': time.time() - start_time
            }

        # Enrich steps with sets_variables
        requests_lookup = {(req.get('name'), req.get('folder_path')): req
                           for req in requests_data.get('requests', [])}
        for step in plan.get('steps', []):
            key = (step.get('request_name'), step.get('folder_path', ''))
            req_data = requests_lookup.get(key)
            if req_data:
                step['sets_variables'] = req_data.get('variables_set', [])

        print(f"  Plan: {plan.get('plan_name', 'Unnamed')}")
        print(f"  Summary: {plan.get('summary', 'N/A')}")
        print(f"  Steps: {len(plan.get('steps', []))}")
        print(f"\n  Plan Details:")
        print(json.dumps(plan, indent=4))

        # Phase 3: Execute via Newman
        print(f"\n{'=' * 70}")
        print("PHASE 3: EXECUTION (Newman)")
        print(f"{'=' * 70}")

        results = await self._run_all_steps(plan, requests_data, env_data, full_collections)

        # Determine overall status
        planned_test_steps = [s for s in plan.get('steps', []) if s.get('type') == 'test']
        executed_test_ids = {r['step_id'] for r in results if r.get('step_type') == 'test'}
        missing_test_ids = {s['step_id'] for s in planned_test_steps} - executed_test_ids

        if not planned_test_steps:
            status = 'failed'
            status_reason = 'No test steps in plan (only setup/teardown)'
        elif missing_test_ids:
            status = 'failed'
            status_reason = f'{len(missing_test_ids)} test step(s) not executed'
        elif not all(r.get('passed', False) for r in results if r.get('step_type') != 'teardown'):
            status = 'failed'
            status_reason = ''
        elif plan.get('skipped_test_cases'):
            status = 'passed_partial'
            status_reason = f"{len(plan['skipped_test_cases'])} test case(s) skipped from strategy"
        else:
            status = 'passed_full'
            status_reason = ''

        # Log teardown failures as warnings (don't affect status)
        teardown_failures = [r for r in results if r.get('step_type') == 'teardown' and not r.get('passed')]
        if teardown_failures:
            print(f"  WARNING: {len(teardown_failures)} teardown step(s) failed (ignored for status)")
            for r in teardown_failures:
                print(f"    - {r.get('request_name')}: {r.get('error', 'unknown')}")

        summary = {
            'status': status,
            'status_reason': status_reason,
            'ticket': ticket_context.get('key'),
            'collections': collection_names,
            'total_steps': len(results),
            'passed': sum(1 for r in results if r.get('passed')),
            'failed': sum(1 for r in results if not r.get('passed')),
            'skipped_test_cases': plan.get('skipped_test_cases', []),
            'token_usage': self.token_tracker.summary()
        }

        if status == 'failed':
            summary['failed_steps'] = [
                {
                    'step_id': r.get('step_id'),
                    'request_name': r.get('request_name'),
                    'error': r.get('error') or f"HTTP {r.get('status_code', 'N/A')}"
                }
                for r in results if not r.get('passed')
            ]

        # Print JIRA report
        newman_duration_ms = sum(r.get('response_time_ms') or 0 for r in results)
        wall_time_s = time.time() - start_time
        validation_duration_s = wall_time_s - planning_duration_s - (newman_duration_ms / 1000)

        report = self._format_jira_report(
            plan, results, ticket_context.get('key'), collection_names,
            status=status,
            status_reason=status_reason,
            newman_duration_ms=newman_duration_ms,
            planning_duration_s=planning_duration_s,
            validation_duration_s=validation_duration_s,
            wall_time_s=wall_time_s
        )
        print(f"\n{report}")

        summary['report'] = report
        summary['wall_time_s'] = time.time() - start_time

        return summary

    # =========================================================================
    # PLAN GENERATION
    # =========================================================================
    async def _generate_plan(
            self,
            test_strategy: str,
            ticket_context: Dict[str, Any],
            requests_data: Dict[str, Any],
            env_data: Dict[str, Any],
            full_collections: List[Dict[str, Any]],
            collection_names: List[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Use LLM to generate execution plan with retry for unresolved variables"""

        # Get environment variable names (so LLM knows what's available)
        env_values = env_data.get('environment', env_data).get('values', [])
        env_var_names = [v['key'] for v in env_values if v.get('key') and v.get('enabled', True)]

        # Add collection variable keys
        collection_vars = requests_data.get('variable_keys', [])
        collection_variables_dict = requests_data.get('collection_variables', {})
        all_available_vars = env_var_names + collection_vars

        # BUILD MINIMAL REQUEST FORMAT
        # Filter out generic test names to reduce token count
        skip_patterns = [
            "status code",
            "response is success",
            "response code is success",
            "transient error",
            "verify success code",
            "status message is success",
            "response status code"
        ]

        minimal_requests = []
        for req in requests_data.get('requests', []):
            # Filter test names: remove generic assertions
            test_names = req.get("test_names", [])
            filtered = [t for t in test_names if not any(p in t.lower() for p in skip_patterns)]

            minimal_requests.append({
                "name": req.get("name", ""),
                "uid": req.get("postman_uid", ""),
                "path": req.get("folder_path", ""),
                "endpoint": req.get("endpoint", ""),
                "collection": req.get("_source_collection", ""),
                "tests": filtered,
                "uses": req.get("variables_used", []),
                "sets": req.get("variables_set", []),
            })

        print(f"  Minimal format: {len(json.dumps(minimal_requests)):,} chars")

        clean_context = {k: v for k, v in ticket_context.items() if k not in _EXCLUDED_FOR_LLM}

        # Load domain context
        domain_context = ""
        for name in (collection_names or []):
            path = f"domain_context/{name}.md"
            if os.path.exists(path):
                with open(path) as f:
                    domain_context += f.read() + "\n"
                print(f"  Domain context loaded: {name} ({len(domain_context)} chars)")

        planning_prompt = f"""
            You are a QA automation expert. Create an execution plan for API testing.

            # INPUT DATA
            
            ## JIRA TICKET
            {json.dumps(clean_context, indent=2)}

            ## TEST STRATEGY (from Test Plan ticket - wiki markup format)
            {test_strategy}
            
            ## DOMAIN CONTEXT (collection-specific rules - FOLLOW THESE)
            {domain_context if domain_context else "None provided"}

            ## AVAILABLE ENVIRONMENT VARIABLES
            These variables are already available (do not need to be fetched):
            {json.dumps(all_available_vars, indent=2)}
            
            ## COLLECTION VARIABLES (with values)
            Base URLs and structural config shared across the collection:
            {json.dumps(collection_variables_dict, indent=2)}
           
            ## EXECUTION CONTEXT
            Current date: {datetime.now().strftime('%Y-%m-%d')}

            ## AVAILABLE REQUESTS (Minimal Format)
            Each request has:
            - name: Request name
            - uid: Postman UID (use this for postman_uid in your plan)
            - path: Folder path
            - collection: Source collection name (include this in your plan)
            - uses: Variables this request NEEDS (must be available before running)
            - sets: Variables this request CREATES (available for subsequent requests)

            {json.dumps(minimal_requests, separators=(',', ':'))}
            
            ## DATA SOURCE PRIORITIES
            - JIRA TICKET: Context about the bug / feature, use for understanding the problem
            - TEST STRATEGY: Describes WHAT to validate (objectives, expected outcomes)
            - AVAILABLE REQUESTS: Describes HOW to test - source of truth for field names, structure, endpoints

            # INSTRUCTIONS

            Create an executable test plan by:
            1. **Analyzing the Test Strategy**: Understand what needs to be tested
            2. **Finding Matching Requests**: Map test cases to actual requests in the collection
            3. **Resolving Dependencies**: Identify ALL setup requests needed before tests can run
            4. **Building Execution Order**: Order steps so dependencies are satisfied

            ## ATOMIC SETUP FOLDERS & RECURSIVE DEPENDENCIES (HIGHEST PRIORITY)

            When you select a TEST request, you MUST look for its corresponding setup folder:
            
            1. Identify the test's folder path (e.g. "Feature/Tests/MyTest")
            2. Check for a sibling "setup" folder (e.g. "Feature/setup") or parent setup (e.g. "Feature/respond_setup")
            3. If a setup folder exists, you MUST include ALL requests from it in strict order.
            4. For every request in that setup folder, CHECK its "uses" field.
               - If a setup request uses a variable (e.g. "roleID") that is NOT set by a previous setup step, you MUST find the request that provides it (e.g. "Get Roles").
               - Once you find the provider request, CHECK if it also has missing dependencies (e.g. "Get Roles" might need "Verify Tenant").
               - ADD the entire chain of provider requests as "Global Setup" steps at the very beginning.
               
            **Reason:** Setup folders often depend on global data (Roles, Constants) that exists outside the folder. Setup requests often have their own dependencies. All these can cause HTTP 500 errors.
            
            Run order: 
            1. Global Dependencies (inferred from setup requests)
            2. Parent folder setup
            3. Feature folder setup
            4. Tests
            
            RULES:
            - You CANNOT skip setup steps to "optimize" or "focus on latency".
            - You MUST include the ENTIRE setup folder content in strict order.
            - Missing setup steps will cause the test to fail (HTTP 500/404).
            
            ## DEPENDENCY RESOLUTION (CRITICAL)

            For each request you plan to use, check its "uses" field.
            This contains ALL variables that request needs.

            For EACH variable in "uses", determine its source:

            1. **AVAILABLE**: Variable is in AVAILABLE ENVIRONMENT VARIABLES list above
               - No action needed

            2. **SET BY ANOTHER REQUEST**: Variable appears in "sets" field of another request
               - ADD that request as a setup step BEFORE the current request
               - If THAT request also has unresolved variables in "uses", resolve them first (recursive)

            3. **NAME-BASED INFERENCE (FALLBACK)**: 
               - If a variable is missing from "sets", search request names for the entity (e.g. need "managedServiceUserRoleID" -> search for "Get Roles").
               - **CRITICAL:** The inferred request MUST match the Tenant/Folder rules defined in "MATCHING RULES" below.
               - If multiple matches exist, pick the one from the same "collection" and "path".
               
            4. **UNRESOLVED**: Cannot find source after checking all above
               - Add to unresolved_variables array

            IMPORTANT: Resolve variables recursively. If setup request A provides variable X, but request A 
            itself needs variable Y, you must first add a setup step that provides Y. 
            "collection" field is REQUIRED for ALL steps (including new requests)

            MATCHING RULES:

            When selecting setup and test requests, ensure variable names MATCH EXACTLY:

            1. Look at the TEST request's "uses" field
            2. Find SETUP requests whose "sets" field contains THOSE EXACT variable names
            3. Setup and test requests should typically be from the SAME tenant/folder structure

            EXAMPLE:
            - Test request uses: ["tenant_3_UserPassword_credentialID", "tenantID_3"]
            - Find setup whose sets contains: "tenant_3_UserPassword_credentialID"
            - Do NOT use setup that sets: "tenant_1_UserPassword_credentialID" (WRONG TENANT)

            If variables don't match exactly, the test will FAIL.

            ## EXECUTION ORDER

            Order steps so dependencies are satisfied:
            1. Setup steps FIRST (fetch required data, create test data)
            2. Test steps NEXT (the actual test scenarios)
            3. **State Verification (MANDATORY)**:
               - If a Test Action modifies data (Create, Update, Delete), you MUST add a subsequent GET request to confirm the server state.
               - **Reasoning**: HTTP 200/201 is not proof. You must verify the resource exists (or doesn't).
               - **Examples**:
                 * **Create (Add)**: Action "Create User" -> Next Step "Get User" (Verify it exists with correct data).
                 * **Update (Positive)**: Action "Update Name" -> Next Step "Get User" (Verify name IS updated).
                 * **Update (Negative)**: Action "Update (Invalid)" -> Next Step "Get User" (Verify name is UNCHANGED).
                 * **Delete**: Action "Delete User" -> Next Step "Get User" (Verify 404 Not Found).
            4. Teardown steps LAST (cleanup created data)

            ## STEP TYPES

            - "setup" = Creates data/state required by tests (e.g., fetch user, create location, save credential)
            - "test" = The actual test that validates the ticket requirements
            - "teardown" = Cleanup after tests (e.g., remove credential, delete location)

            ## TEST TYPE CLASSIFICATION (CRITICAL - READ CAREFULLY)

            For each step, specify test_type:

            1. **test_type: "existing"** - Use request exactly as it exists in collection
               - Include postman_uid (the "uid" field from the request)

            2. **test_type: "existing"** with **additional_assertions** - Extend existing request
               - Use when the request needs extra validation beyond its built-in tests

            3. **test_type: "existing"** with **override** - Modify existing request for a different test scenario
               USE ONLY WHEN: The endpoint exists BUT you need to change specific values in an existing request (e.g., test with invalid ID, different date range).
               REQUIREMENTS:
               - Include postman_uid (the "uid" field from the request)
               - Provide "assertions" for validation (existing test scripts are skipped when override is used)
               OVERRIDE STRUCTURE:
               "override": {{
                   "body": {{ ... }},
                   "headers": {{ ... }}, 
                   "query": {{ ... }},
                   "path": "new/url/path/with/{{variables}}",
                   "url": "full URL override (use path instead when only the path changes)"
               }}
               PATH OVERRIDE: Use when a request has a variable in its URL path 
               but you need to substitute it with a different variable.
               Example: original path uses {{userA_ID}} but you need {{userB_ID}} — 
               override with "path": "api/v1/users/{{userB_ID}}/profile"
               Only the path after the host is replaced; host, protocol, and query params are preserved.
               BODY OVERRIDE (if present)- CRITICAL:
               
               **STEP 1: FETCH ORIGINAL BODY (REQUIRED)**
               Before writing ANY override, you MUST call the get_request_body tool:
               - Call: get_request_body(postman_uid="<uid of the request>")
               - This returns the COMPLETE body with all required fields
               - This is the ONLY source of truth for field names and JSON structure
               - Do NOT use field names from the JIRA ticket — ticket language often differs from API field names
               
               **STEP 2: SPECIFY OVERRIDE FIELDS**

                How overrides are merged with the original body during execution:
                - SCALAR fields (string, number, boolean): Override value replaces original value
                - DICT fields: Deep merged — only changed fields overwrite, unchanged fields preserved automatically
                - ARRAY fields: Replaced entirely — override array REPLACES original array completely

                For SCALAR and DICT fields:
                - Include ONLY the fields that need different values for your test
                - All other fields from the original body are preserved automatically during execution
                - Do NOT invent values — if a field isn't being tested, do not include it in the override
                
                For nested changes, include the entire path to the field:
                Original: {{"searchRequest": {{"filters": [...], "name": "old", "limit": 10}}}}
                To change name: {{"searchRequest": {{"name": "newValue"}}}}
                Result: searchRequest.filters and searchRequest.limit preserved, only searchRequest.name changes

                For ARRAY fields, provide the COMPLETE array — arrays are replaced entirely, not merged:
                  - Include ALL elements (even ones you are not changing)
                  - Each element MUST have ALL its fields from the original — do not drop fields
                  - Only change the specific VALUES you need
                  
                WRONG: Original element has {{"key1": "A", "key2": "B"}} → override {{"key1": "C"}} 
                Result: "key2" is LOST. The API receives only {{"key1": "C"}} — test fails.
                CORRECT: Original element has {{"key1": "A", "key2": "B"}} → override {{"key1": "C", "key2": "B"}}
                Result: Both fields preserved, only "key1" value changed.

                Original: "filters": [{{"name": "status", "values": ["active"]}}, {{"name": "type", "values": ["A", "B"]}}]
                
                Change a value:
                "filters": [{{"name": "status", "values": ["draft"]}}, {{"name": "type", "values": ["A", "B"]}}]
                
                Add a filter:
                "filters": [{{"name": "status", "values": ["active"]}}, {{"name": "type", "values": ["A", "B"]}}, {{"name": "role", "values": ["admin"]}}]
                
                Remove a filter:
                "filters": [{{"name": "status", "values": ["active"]}}]
                
                For dynamic values, use {{{{variable}}}} syntax — Newman substitutes at runtime:
                "tenantID": "{{{{tenantID}}}}"
                "userID": "{{{{userID}}}}"
                
                **STEP 3: VERIFY DATA MATCHING (CRITICAL)**
                If your override includes filters that query data created in Setup:
                - **Filter Alignment**: For each filter, verify Setup data will match.
                  * Check: What values does the Setup request create? (dates, statuses, types, etc.)
                  * Verify: Does your filter include those values?
                  * Examples: 
                    - If Setup creates data with status "pending", a filter for "completed" will return empty results.
                    - If Setup uses a hardcoded date from 2020, a filter for "yesterday" will return empty results.
                    - If Setup creates data today ({datetime.now().strftime('%Y-%m-%d')}), a filter for past dates will return empty results.
                - **Safe Default**: If the original request has no filters, do not add any. If the original has filters that won't match Setup data, remove them.
                - **Final Check**: Before finalizing, ask: "Will these filters find the data my Setup creates?"
                
                **WHY THIS MATTERS:**
                - Setup steps may create data with hardcoded values — override filters MUST match that data or the test will return empty results
                - Setup steps may creates records at runtime (today: {datetime.now().strftime('%Y-%m-%d')}), but the original request may filter for a past date range — those filters will miss the newly created data
                - get_request_body is the source of truth for field names and structure — do not use field names from test strategy

                OVERRIDE CONSTRAINTS (CRITICAL):
                - ALLOWED: Change field values ONLY if required by the test strategy
                - Do NOT invent values — if a field isn't being tested, do not include it in the override
                - NEVER invent reference values (IDs, keys, codes, identifiers that must match an existing system entity). Valid sources: original body, environment variables, variables set by previous steps, or the JIRA ticket. Do NOT use references from the test strategy — these are often placeholders. If it's not in a valid source, skip the test case.
                - NOT ALLOWED: Change field names, object keys, or JSON structure
                - Preserve exact field names from the original request body unless the source JIRA ticket explicitly specifies a different field name
                - TEST STRATEGY describes WHAT to test, not HOW — do not copy field names or filter names from TEST STRATEGY
                - AVAILABLE REQUESTS (from get_request_body) is the source of truth for structure
                Examples:
                  ✓ CORRECT: ["valueA"] → ["valueB"]  
                  ✓ CORRECT: "userID": "{{{{existingVar}}}}" (from environment or previous step)
                  ✓ CORRECT: "userID": "abc-456" (value from original body or source ticket)
                  ✗ WRONG: "originalFieldName" → "differentFieldName"
                  ✗ WRONG: "userID": "made_up_123" (ID not from original body, variables, or source ticket)
                
                HEADERS / QUERY OVERRIDE (if present):
                - Merged with original — only specify fields to add or change
               
            4. **test_type: "new"** - Create completely new request
           - Use ONLY when ALL of these are true:
             a) The API endpoint does NOT exist in ANY request in the collection
             b) You have searched all requests and confirmed no match
             c) The API endpoint can be determined from the JIRA ticket or existing requests.
                TEST STRATEGY is for guidance only — use JIRA ticket and COLLECTION VARIABLES as source of truth for URLs.
           - NOT allowed for setup or teardown steps
           - You must specify: method, endpoint, headers, body, assertions
           - **BASE URL:** Check COLLECTION VARIABLES for base URL variables and their values.
             Look at existing requests that hit the same API to determine which variable to use.
             Always prefix endpoint with the appropriate {{{{variable}}}} — do NOT use bare paths like "/v3/endpoint".
           - When using a base URL variable, look at existing requests that use the SAME variable and copy their path pattern. Do NOT add path segments that may already be included in the variable value.
           - If you cannot determine the complete endpoint URL, add to skipped_test_cases instead
                   
            ## ASSERTION COVERAGE (REQUIRED FOR TEST STEPS)

            For each TEST step (type: "test"), you MUST:

            1. **Extract Required Assertions** from the TEST STRATEGY
               - Look at "expected_result", "assertions", or similar fields
               - Example: "field.nestedField equals 'expectedValue'"

            2. **Check Existing Coverage** in the request's "tests" field
               - These are the built-in Postman assertions

            3. **Add Missing Assertions**
               - If a strategy assertion is NOT covered by existing tests, add it
               - If using "override" or "new"": provide ALL assertions in "assertions" field (existing tests are skipped)
               - If NOT using "override": add missing ones to "additional_assertions"
               
            EXAMPLE (no override):
            Strategy says: "Verify fieldA is X and fieldB is Y"
            Request tests: ["Status Code is 200", "fieldA is X"]
            Missing: "fieldB is Y"
            → Add: "additional_assertions": ["fieldB equals Y"]

            EXAMPLE (with override):
            Strategy says: "Verify invalid input returns error"
            Using override to change input value
            → Add: "assertions": ["Response indicates error", "Response contains error message"]

            Even if an existing request seems to match, ALWAYS compare its "tests" against strategy requirements.

            ## ASSERTION GUIDELINES (CRITICAL)
            
            Ask: "If the bug existed or the feature was broken, would this assertion fail?"
            If your assertion passes regardless of whether the bug exists, it's useless.
            Always assert the CORRECT (fixed) behavior, not the buggy behavior.
            The test should PASS when the fix works and FAIL when the bug still exists.
            
            When creating assertions:

            1. **Smart Status Assertions**:
               - Many APIs return HTTP 200 with error in response body (e.g., `responseCode: "Failed"`).
               - **Preferred:** "Response indicates success" or "Response indicates error" (Validator checks both status codes and error indicators in body).

            2. **Field Assertions**:
               - Assert the presence of logical fields described in the ticket.
               - **Do not guess nesting.** Just state the logical field name you expect.
               - Example: "Response contains id", "status is Active"
               
            3. Verify Values, Not Just Existence
                - **WEAK:** "Response contains field", "field is not empty"
                - **STRONG:** "field equals 'expectedValue'", "field has N elements", "field is not null"
                            
            4. **Error Messages**:
               - If exact message specified in ticket: "Response contains 'Invalid parent ID'"
               - If not specified: "Response contains error message"
               
            ### 5. Prohibited Patterns
                - **NEVER** write "Status code is 400" or "Status code is 500" — always use "Response indicates error"
                - **NEVER** invent compound field names by concatenating words (e.g., "entityNameID", "objectTypeId")
                - Instead use: "entity id is not null", "entity name equals 'expectedValue'", "Response contains expected entity field"
                        
            ## WHAT TO INCLUDE

            For each test case in the strategy:
            1. Find matching request(s) in the collection
            2. Identify ALL setup requests needed (use ONLY existing requests)
            3. Include teardown/cleanup if available (use ONLY existing requests)

            ## WHAT TO SKIP

            Add to skipped_test_cases if ANY of these are true:
            - No matching request exists AND the endpoint cannot be determined from the strategy
            - A matching request exists but the test requires reference values (IDs, keys, codes) that are not available in the original body, environment variables, previous steps, or the JIRA ticket
            
            Do NOT list manual test cases as skipped — Agent 2 only executes API tests, manual tests are out of scope by definition.
            
            When adding to skipped_test_cases, the reason MUST include:
            - Which endpoint or request was considered (if any)
            - What specific blocker prevented execution

            # OUTPUT FORMAT

            Return ONLY valid JSON:

            {{
                "plan_name": "Execution plan for {ticket_context.get('key', 'Unknown')}",
                "summary": "What this plan tests",
                "total_test_cases_from_strategy": <number of test cases in strategy>,
                "test_cases_covered": <number that have matching requests>,
                "test_cases_skipped": <number skipped due to no match>,
                "steps": [
                    {{
                        "step_id": 1,
                        "type": "setup|test|teardown",
                        "test_type": "existing",
                        "request_name": "EXACT name from available requests",
                        "folder_path": "EXACT path from available requests",
                        "collection": "EXACT collection name",
                        "postman_uid": "uid from available requests",
                        "reason": "Why this step is needed",
                        "additional_assertions": []  // Required for test steps, optional for others
                    }},
                    {{
                        "step_id": 2,
                        "type": "test",
                        "test_type": "existing",
                        "request_name": "EXACT name from available requests",
                        "folder_path": "EXACT path from available requests",
                        "collection": "EXACT collection name",
                        "postman_uid": "uid from available requests",
                        "reason": "Why this step is needed",
                        "override": {{
                            "body": {{"fieldToChange": "invalidValue"}}
                        }},
                        "assertions": ["Response indicates error", "response contains error"],
                    }},
                    {{
                        "step_id": 3,
                        "type": "test",
                        "test_type": "new",
                        "request_name": "Descriptive name for new test",
                        "collection": "REQUIRED - collection to use for variables",
                        "method": "POST",
                        "endpoint": "/api/endpoint/path",
                        "headers": [
                            {{"key": "Content-Type", "value": "application/json"}}
                        ],
                        "body": {{"field": "value"}},
                        "assertions": [
                            "Status code is 200",
                            "response contains credential object"
                        ],
                        "reason": "Testing new API functionality"
                    }},
                ],
                "skipped_test_cases": [
                    {{
                        "title": "Test case title from strategy",
                        "reason": "No matching request found in collection"
                    }}
                ],
                "unresolved_variables": ["list any variables that truly cannot be resolved"],
                "notes": "Any warnings or additional context"
            }}
            
            # AVAILABLE TOOLS
            
            You have access to these tools during planning:
            
            ## get_request_body
            Fetches the complete request body from a Postman request.
            
            **When to use:** ALWAYS before creating a body override
            **Parameters:** postman_uid (string) - UID of the request
            **Returns:** Complete JSON body with all fields
            
            Example:
            - You need to override "Search Users" request (uid: "abc-123")
            - FIRST call: get_request_body(postman_uid="abc-123")  
            - Tool returns: {{"RequestHeader": {{"tenantID": "{{{{tenantID}}}}"}}, "searchRequest": {{"filters": []}}}}
            - THEN build override starting from that complete structure
            
            **CRITICAL:** Do NOT guess or assume body structure. ALWAYS fetch it first.

            ## IMPORTANT

            - Use EXACT request_name, folder_path, collection, and postman_uid (uid) from available requests
            - **COPY UIDs EXACTLY** The "uid" field must be copied character-for-character. Do NOT truncate or modify UIDs. 
            - Every variable in "uses" must either be: in environment OR in "sets" of a previous step
            - If a variable provider request exists in the collection, you MUST include it as a setup step
            - test_type: "new" is ONLY allowed for test steps, NOT for setup or teardown
            - For TEST steps without override: include "additional_assertions" array (use [] if fully covered)
            - For TEST steps with override or new: include "assertions" array

            Return ONLY the JSON object.
            """

        # Build requests lookup for validation
        requests_lookup: Dict[tuple, Dict] = {}
        for req in requests_data.get('requests', []):
            key = (req.get('name'), req.get('folder_path'))
            requests_lookup[key] = req

        # Build env_vars for validation
        env_vars = {}
        env_values = env_data.get('environment', env_data).get('values', [])
        for var in env_values:
            if var.get('key') and var.get('enabled', True):
                env_vars[var['key']] = var.get('value', '')
        for key in requests_data.get('variable_keys', []):
            env_vars[key] = ''

        max_retries = config.EXEC_PLAN_MAX_RETRIES
        current_prompt = planning_prompt
        retry_feedback = ""

        for attempt in range(max_retries + 1):
            try:
                if attempt == 0:
                    print(f"  Building execution plan...")
                else:
                    print(f"  Retry {attempt}: Rebuilding plan...")

                # Tool handler that wraps _execute_planning_tool with full_collections
                def tool_handler(name, args):
                    print(f"    Tool: {name}({args})")
                    result = self._execute_planning_tool(name, args, full_collections)
                    result_preview = str(result)[:200] + "..." if len(str(result)) > 200 else str(result)
                    print(f"    Result: {result_preview}")
                    return result

                response = self.provider.generate_with_tools(
                    prompt=current_prompt,
                    tool_definitions=TOOL_DEFINITIONS,
                    tool_handler=tool_handler,
                    max_iterations=config.EXEC_PLAN_MAX_TOOL_CALLS
                )
                self.token_tracker.track(response, "planning")

                if response.text:
                    plan = self._parse_json_response(response.text)

                    if not plan:
                        if attempt < max_retries:
                            print(f"  Plan response was not valid JSON, retrying...")
                            retry_feedback += f"""

                            ## ATTEMPT {attempt + 1} - INVALID RESPONSE
        
                            Your previous response could not be parsed as a valid JSON execution plan.
                            Return ONLY the final JSON execution plan object. No additional text before or after.
                            """
                            current_prompt = planning_prompt + retry_feedback
                            continue
                        else:
                            print(f"  ERROR: Failed to parse plan after {max_retries + 1} attempts")
                            return None

                    # VALIDATION 1: Check for unresolved variables (no LLM, cheap)
                    unresolved, available_vars = self._find_unresolved_variables(plan, requests_lookup, env_vars, full_collections)

                    if unresolved:
                        if attempt < max_retries:
                            print(f"  Unresolved variables found: {[u['variable'] for u in unresolved]}")
                            retry_feedback += self._build_retry_prompt(unresolved, attempt + 1, available_vars, plan)
                            current_prompt = planning_prompt + retry_feedback
                            continue
                        else:
                            print(f"  WARNING: Could not resolve variables after {max_retries} retries")
                            for u in unresolved:
                                print(f"    - {u['variable']} (Step {u['step_id']}: {u['request_name']})")
                            plan['_planning_failed'] = True
                            plan['_failure_reason'] = f"Could not resolve variables after {max_retries} retries"
                            plan['_unresolved_details'] = unresolved
                            return plan

                    # VALIDATION 2: Judge validates override/new requests (LLM call)
                    steps_to_validate = [
                        s for s in plan.get('steps', [])
                        if s.get('override') or s.get('test_type') == 'new'
                    ]

                    if steps_to_validate:
                        print(f"  Validating {len(steps_to_validate)} custom request(s) with judge...")

                        # Collect variables set by all prior steps
                        prior_vars = set(all_available_vars)
                        for step in plan.get('steps', []):
                            key = (step.get('request_name'), step.get('folder_path', ''))
                            req_data = requests_lookup.get(key)
                            if req_data:
                                for var in req_data.get('variables_set', []):
                                    if var:  # skip None/empty strings
                                        prior_vars.add(var)

                        validation = await self._validate_custom_requests(
                            steps_to_validate,
                            full_collections,
                            ticket_context,
                            list(prior_vars)
                        )

                        judge_summary = validation.get('summary', 'No summary')

                        if not validation.get('approved'):
                            if attempt < max_retries:
                                print(f"  Judge rejected plan: {judge_summary}")
                                retry_feedback += self._build_judge_retry_prompt(validation, attempt + 1)
                                current_prompt = planning_prompt + retry_feedback
                                continue
                            else:
                                print(f"  WARNING: Judge still rejecting after {max_retries} retries")
                                print(f"  Summary: {judge_summary}")
                                for step in validation.get('steps', []):
                                    if not step.get('approved'):
                                        print(f"    - Step {step['step_id']}: {step.get('issues', [])}")
                                plan['_planning_failed'] = True
                                plan['_failure_reason'] = f"Judge rejected plan after {max_retries} retries: {judge_summary}"
                                return plan
                        else:
                            print(f"  Judge approved plan")

                    # All validations passed
                    return plan

                else:
                    print(f"  ERROR: Empty response from LLM")
                    return None

            except LLMRateLimitError:
                print(f"  Rate limited, waiting 60s...")
                await asyncio.sleep(60)
                continue
            except Exception as e:
                print(f"  ERROR: Plan generation failed: {e}")
                import traceback
                traceback.print_exc()
                return None

        return None

    def _parse_json_response(self, text: str) -> Optional[Dict[str, Any]]:
        """Parse JSON from LLM response"""
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            # Fallback: try to extract JSON if wrapped in markdown
            text_stripped = text.strip()
            if '```' in text_stripped:
                text_stripped = text_stripped.split('```')[1]
                if text_stripped.startswith('json'):
                    text_stripped = text_stripped[4:]
                text_stripped = text_stripped.split('```')[0]
                try:
                    return json.loads(text_stripped.strip())
                except json.JSONDecodeError:
                    pass

            # Log what we actually received
            preview = text[:500] if text else "(empty)"
            print(f"  ERROR: Failed to parse JSON. Response preview: {preview}")
            return None

    def _find_unresolved_variables(
            self,
            plan: Dict[str, Any],
            requests_lookup: Dict[tuple, Dict],
            env_vars: Dict[str, str],
            full_collections: List[Dict[str, Any]] = None
    ) -> tuple[List[Dict[str, Any]], set]:
        """Check if all variables in the plan can be resolved"""

        available = set(env_vars.keys())
        unresolved = []

        for step in plan.get('steps', []):
            step_id = step.get('step_id')
            request_name = step.get('request_name')
            folder_path = step.get('folder_path', '')
            step_type = step.get('type', 'test')  # Default to test

            # New requests: extract {{variables}} from endpoint + body and validate
            if step.get('test_type') == 'new':
                endpoint = step.get('endpoint', '')
                body_str = json.dumps(step.get('body', {})) if step.get('body') else ''
                headers_str = json.dumps(step.get('headers', [])) if step.get('headers') else ''
                combined = endpoint + ' ' + body_str + ' ' + headers_str
                new_vars = re.findall(r'\{\{([^}]+)\}\}', combined)
                for var in new_vars:
                    if var.startswith('$'):  # Postman built-in
                        continue
                    if var not in available:
                        unresolved.append({
                            'step_id': step_id,
                            'request_name': request_name,
                            'variable': var
                        })
                # Register variables this new step produces
                for var in step.get('sets_variables', []):
                    available.add(var)
                continue

            # Get request metadata
            key = (request_name, folder_path)
            req_data = requests_lookup.get(key)
            if not req_data:
                for var in step.get('sets_variables', []):
                    available.add(var)
                continue

            # --- THE FIX IS HERE ---
            # We skip validation for SETUP and TEARDOWN steps.
            # Setup steps generate variables dynamically (hidden from this python script).
            # Teardown steps depend on those hidden variables.
            # Checking them statically causes false failures.
            if step_type not in ['setup', 'teardown']:

                # Find variables set by this request's own prerequest_script
                prerequest_script = req_data.get('prerequest_script', '')
                prerequest_sets = set(re.findall(r'pm\.environment\.set\(["\']([^"\']+)["\']', prerequest_script))

                # If step has an override, check what variables remain AFTER applying it
                if step.get('override') and full_collections:
                    postman_uid = step.get('postman_uid') or req_data.get('postman_uid')
                    if postman_uid:
                        item, _ = self._find_request_by_uid(full_collections, postman_uid)
                        if item:
                            temp_item = json.loads(json.dumps(item))
                            temp_item = self._apply_override(temp_item, step['override'])
                            if temp_item:
                                final_vars = set(re.findall(r'\{\{([^}]+)\}\}', json.dumps(temp_item)))
                            else:
                                final_vars = set(req_data.get('variables_used', []))
                        else:
                            final_vars = set(req_data.get('variables_used', []))
                    else:
                        final_vars = set(req_data.get('variables_used', []))
                else:
                    # No override — use original metadata
                    final_vars = set(req_data.get('variables_used', []))

                for var in final_vars:
                    if var.startswith('$'):  # Postman built-in dynamic variable
                        continue
                    if var not in available and var not in prerequest_sets:
                        unresolved.append({
                            'step_id': step_id,
                            'request_name': request_name,
                            'variable': var
                        })

            # We still REGISTER the variables these steps produce so subsequent steps can use them.
            for extract in step.get('extract', []):
                available.add(extract.get('save_as'))

            for var_set in req_data.get('variables_set', []):
                available.add(var_set)

            # Also register variables declared in the plan (covers cases
            # where sync didn't detect them from test scripts)
            for var in step.get('sets_variables', []):
                available.add(var)

        return unresolved, available

    def _build_retry_prompt(self, unresolved: List[Dict], attempt: int,
                            available_vars: set = None, plan: Dict[str, Any] = None) -> str:
        """Build prompt explaining what variables are missing"""

        # Group by variable
        by_variable = {}
        for item in unresolved:
            var = item['variable']
            if var not in by_variable:
                by_variable[var] = []
            by_variable[var].append(f"Step {item['step_id']}: {item['request_name']}")

        details = ""
        for var, steps in by_variable.items():
            details += f"\n- {var}\n"
            details += f"  Needed by: {', '.join(steps)}\n"

        step_vars_text = ""
        if plan:
            for step in plan.get('steps', []):
                sets = step.get('sets_variables', [])
                if sets:
                    step_vars_text += f"\n  Step {step['step_id']} ({step['request_name']}): sets {sets}"

        prompt = f"""

            ## ATTEMPT {attempt} - PLAN VALIDATION FAILED - MISSING SETUP STEPS
            
            Your plan has steps that use variables which are never set. The execution will fail because these variables will be unresolved.
        
            Unresolved variables:
            {details}"""

        if step_vars_text:
            prompt += f"""
            
            Variables SET by current plan steps:
            {step_vars_text}"""

        prompt += """

            ## How to fix:

            1. Search the AVAILABLE REQUESTS for a request whose "sets" field contains the missing variable. Add it as a setup step BEFORE the step that needs it.
            2. If the failing step is from a DIFFERENT folder/flow than your setup steps, replace it with a request from the SAME folder that uses the variables your setup steps already provide.
            3. Make sure ALL steps use requests from the SAME tenant/folder. Do not mix variable prefixes across different flows.
            4. For each unresolved variable, decide: does it need a value from a previous API call (like an ID or token), or is it simple test data that you can fill in yourself? If it's simple test data, override it with a literal value. Example: override name with "Jon Smith", email with "test@test.com", phone with "5551234567", date with a Unix epoch milliseconds timestamp, comment with "Test comment".
            
            Generate a corrected plan with all necessary setup steps included.
            """

        return prompt

    # =========================================================================
    # EXECUTION (Newman)
    # =========================================================================
    async def _run_all_steps(
            self,
            plan: Dict[str, Any],
            requests_data: Dict[str, Any],
            env_data: Dict[str, Any],
            full_collections: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Run ALL steps in one Newman call (collection variables persist).
        Then parse results and do LLM validation for test steps.
        """
        steps = plan.get('steps', [])
        if not steps:
            return []

        # Build lookups
        requests_lookup = {(req.get('name'), req.get('folder_path')): req
                           for req in requests_data.get('requests', [])}

        collections_lookup = {coll.get('_source_collection'): coll
                              for coll in full_collections if coll.get('_source_collection')}

        # Prepare environment
        run_id = uuid.uuid4().hex[:8]
        os.makedirs("data/newman_runs", exist_ok=True)

        working_env = self._prepare_environment(env_data)
        # Remove env vars that will be set dynamically by test scripts.
        # Newman resolves Environment > Globals, so stale env values
        # would shadow fresh values from pm.globals.set() at runtime.
        dynamic_vars = set()
        for step in steps:
            for var in step.get('sets_variables', []):
                dynamic_vars.add(var)
            key = (step.get('request_name'), step.get('folder_path', ''))
            req_data = requests_lookup.get(key)
            if req_data:
                for var in req_data.get('variables_set', []):
                    dynamic_vars.add(var)
        if dynamic_vars:
            working_env['values'] = [
                v for v in working_env.get('values', [])
                if v.get('key') not in dynamic_vars
            ]

        env_path = f"data/newman_runs/env_{run_id}.json"
        with open(env_path, 'w') as f:
            json.dump(working_env, f, indent=2)

        # 1. Build items for combined collection
        items = []
        step_info = []  # Track which steps we actually added
        base_collection = None

        for step in steps:
            step_id = step.get('step_id')
            test_type = step.get('test_type', 'existing')
            collection_name = step.get('collection', '')

            if test_type == 'new':
                item = self._build_new_request_item(step)
                if not base_collection and collection_name:
                    base_collection = collections_lookup.get(collection_name)
            else:
                postman_uid = step.get('postman_uid')
                if not postman_uid:
                    key = (step.get('request_name'), step.get('folder_path', ''))
                    req_data = requests_lookup.get(key)
                    if req_data:
                        postman_uid = req_data.get('postman_uid')

                if not postman_uid:
                    print(f"  Step {step_id}: UID not found, skipping")
                    continue

                item, source_coll = self._find_request_by_uid(full_collections, postman_uid)
                if not item:
                    print(f"  Step {step_id}: Item not found for UID {postman_uid}")
                    continue

                # Sync step name with actual Postman item name (for Newman result matching)
                step['request_name'] = item.get('name', step.get('request_name'))

                item = json.loads(json.dumps(item))  # Deep copy

                # Apply override if present
                if step.get('override'):
                    item = self._apply_override(item, step['override'])
                    if item is None:
                        print(f"  Step {step_id}: Override failed (could not parse original body)")
                        continue

                if not base_collection:
                    base_collection = source_coll

            if item:
                items.append(item)
                step_info.append(step)

        print(f"  [DEBUG] Built {len(items)} items for {len(steps)} steps:")
        for i, item in enumerate(items):
            print(f"    {i + 1}. {item.get('name', 'Unknown')}")

        if not items:
            print("  No items to execute")
            return []

        # 2. Build combined collection
        combined_collection = {
            "info": base_collection.get('info', {
                "name": "Combined Execution",
                "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json"
            }) if base_collection else {
                "name": "Combined Execution",
                "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json"
            },
            "item": items,
            "variable": base_collection.get('variable', []) if base_collection else []
        }

        # 3. Write and run Newman (no --bail so teardown always runs)
        collection_path = f"data/newman_runs/combined_{run_id}.json"
        report_path = collection_path.replace('.json', '_report.json')

        with open(collection_path, 'w') as f:
            json.dump(combined_collection, f, indent=2)

        print(f"  Running {len(items)} steps together...")

        # Before the cmd, create an empty globals file
        globals_path = f"data/newman_runs/globals_{run_id}.json"
        with open(globals_path, 'w') as f:
            json.dump({"values": []}, f)

        cmd = [
            "newman", "run", collection_path,
            "-e", env_path,
            "-g", globals_path,
            "--reporters", "json",
            "--reporter-json-export", report_path,
            "--timeout-request", "30000",
            "--delay-request", "3000"
        ]
        # No --bail: let all steps run (including teardown)

        subprocess.run(cmd, capture_output=True, text=True)

        # 4. Parse results
        newman_results = self._parse_newman_report(report_path)

        # DEBUG: Detailed Newman execution log
        print(f"\n  {'─' * 60}")
        print(f"  NEWMAN EXECUTION LOG ({len(newman_results)} requests)")
        print(f"  {'─' * 60}")

        for i, nr in enumerate(newman_results):
            print(f"\n  [{i + 1}] {nr.get('request_name', 'Unknown')}")
            print(f"      {nr.get('request_method', 'N/A')} {nr.get('request_url', 'N/A')}")

            # Show request headers
            req_headers = nr.get('request_headers', [])
            if req_headers:
                for h in req_headers:
                    if isinstance(h, dict):
                        print(f"      Header: {h.get('key')}: {redact_secrets(h.get('value'))}")

            req_body = nr.get('request_body', '')
            if req_body:
                preview = req_body[:config.RESPONSE_PREVIEW_LENGTH]
                suffix = '...' if len(req_body) > config.RESPONSE_PREVIEW_LENGTH else ''
                print(f"      Body: {redact_secrets(preview)}{suffix}")

            print(f"      → {nr.get('status_code', 'N/A')} ({nr.get('response_time_ms', '?')}ms)")

            resp_body = nr.get('response_body', '')
            if resp_body:
                preview = resp_body[:config.RESPONSE_PREVIEW_LENGTH]
                suffix = '...' if len(resp_body) > config.RESPONSE_PREVIEW_LENGTH else ''
                print(f"      Response: {redact_secrets(preview)}{suffix}")

            assertions = nr.get('newman_assertions', [])
            if assertions:
                failed = [a for a in assertions if not a.get('passed')]
                if failed:
                    print(f"      Assertions: {len(assertions) - len(failed)}/{len(assertions)} passed")
                    for f in failed:
                        print(f"        ✗ {f.get('name')}: {f.get('error')}")

        print(f"\n  {'─' * 60}\n")

        # 5. Map results to steps and do LLM validation
        results = []
        any_failed = False
        used_newman_indices = set()

        for i, step in enumerate(step_info):
            # Find first UNUSED result matching this request name
            newman_result = None
            for idx, nr in enumerate(newman_results):
                if idx not in used_newman_indices and nr.get('request_name') == step['request_name']:
                    newman_result = nr
                    used_newman_indices.add(idx)
                    break

            result = {
                'step_id': step['step_id'],
                'step_type': step['type'],
                'test_type': step.get('test_type', 'existing'),
                'request_name': step['request_name'],
                'passed': False,
                'step': step
            }

            if newman_result:
                result['status_code'] = newman_result.get('status_code')
                result['response_body'] = newman_result.get('response_body', '')
                result['newman_assertions'] = newman_result.get('newman_assertions', [])
                result['request_url'] = newman_result.get('request_url', '')
                result['request_body'] = newman_result.get('request_body', '')
                result['request_method'] = newman_result.get('request_method', '')
                result['response_time_ms'] = newman_result.get('response_time_ms', 0)

                # Check if passed
                newman_assertions = newman_result.get('newman_assertions', [])
                status_code = newman_result.get('status_code') or 0

                has_override = step.get('override') is not None
                is_new = step.get('test_type') == 'new'

                if has_override or is_new:
                    if step['type'] == 'setup':
                        # Setup must succeed even with overrides
                        status_ok = 200 <= status_code < 300
                    else:
                        # Test steps: lenient - LLM validates the rest
                        status_ok = status_code > 0
                    newman_passed = True
                else:
                    # Normal: check 2xx and Newman assertions
                    status_ok = 200 <= status_code < 300
                    newman_passed = all(
                        a.get('passed', False) for a in newman_assertions) if newman_assertions else True

                result['passed'] = status_ok and newman_passed

                if not result['passed']:
                    result[
                        'error'] = f"HTTP {newman_result.get('status_code')}" if not status_ok else "Assertions failed"
                    if step['type'] != 'teardown':
                        any_failed = True

                # Print step result
                has_pending_validation = (
                        step['type'] == 'test' and
                        (step.get('additional_assertions') or step.get('assertions') or step.get('override'))
                )

                if not result['passed']:
                    status_str = "FAILED"
                elif has_pending_validation:
                    status_str = "PENDING VALIDATION"
                else:
                    status_str = "OK"
                print(f"  Step {step['step_id']}: [{step['type'].upper()}] {step['request_name']} - {status_str}")

                if newman_assertions:
                    for a in newman_assertions:
                        icon = "✓" if a.get('passed') else "✗"
                        print(f"      {icon} {a.get('name')}")
                        if not a.get('passed') and a.get('error'):
                            print(f"        Error: {a.get('error')}")

                # Debug on failure
                if not result['passed']:
                    print(f"\n    --- DEBUG REQUEST ---")
                    print(f"    URL: {newman_result.get('request_url', 'N/A')}")
                    print(f"    Body: {newman_result.get('request_body', 'N/A')[:config.RESPONSE_PREVIEW_LENGTH]}")
                    print(f"    --- DEBUG RESPONSE ---")
                    print(f"    Response: {newman_result.get('response_body', 'N/A')[:config.RESPONSE_PREVIEW_LENGTH]}")

            else:
                result['error'] = "No Newman result (not executed)"
                print(f"  Step {step['step_id']}: [{step['type'].upper()}] {step['request_name']} - NOT EXECUTED")
                if step['type'] != 'teardown':
                    any_failed = True

            results.append(result)

        # Check if any failed - skip LLM validation
        if any_failed:
            print(f"\n  Skipping LLM validation - {sum(1 for r in results if not r['passed'])} step(s) failed")
            # Mark override/new test steps as unvalidated (avoid false positives)
            for r in results:
                step = r.get('step', {})
                if (r.get('step_type') == 'test' and r.get('passed') and
                        (step.get('override') or step.get('test_type') == 'new')):
                    r['passed'] = None
                    r['error'] = 'Validation skipped (other steps failed)'
            for r in results:
                r.pop('step', None)
#             self._cleanup_newman_files(run_id)
            return results

        # LOOP 2: LLM validation for test steps(only if all Newman tests passed)
        test_steps_to_validate = [
            r for r in results
            if r['step_type'] == 'test' and (
                    r['step'].get('additional_assertions') or
                    r['step'].get('override') or
                    r['step'].get('test_type') == 'new'
            )
        ]

        if test_steps_to_validate:
            print(f"\n  Running LLM validation for {len(test_steps_to_validate)} test step(s)...")

            for result in test_steps_to_validate:
                step = result['step']

                # Determine which assertions to check
                if step.get('override') or step.get('test_type') == 'new':
                    assertions_to_check = step.get('assertions', [])
                else:
                    assertions_to_check = step.get('additional_assertions', [])

                if not assertions_to_check:
                    continue

                print(f"    Step {step['step_id']}: {step['request_name']} ({len(assertions_to_check)} assertions)")

                llm_result = await self._validate_assertions_with_llm(
                    result.get('response_body', ''),
                    assertions_to_check,
                    {'request_name': step['request_name'], 'http_status_code': result.get('status_code')}
                )

                result['llm_validations'] = llm_result.get('validations', [])

                for v in llm_result.get('validations', []):
                    icon = "✓" if v.get('passed') else "✗"
                    print(f"      {icon} {v.get('assertion')}")
                    if v.get('reason'):
                        print(f"        → {v.get('reason')}")

                if not llm_result.get('all_passed', False):
                    result['passed'] = False
                    result['error'] = "LLM assertions failed"

        # Cleanup step references (not needed in final results)
        for r in results:
            r.pop('step', None)

        # Cleanup temp files
        self._cleanup_newman_files(run_id)

        return results

    def _prepare_environment(self, env_data: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare Newman environment"""
        env_values = env_data.get('environment', env_data).get('values', [])

        return {
            "id": env_data.get('id', uuid.uuid4().hex),
            "name": env_data.get('name', 'Execution Environment'),
            "values": env_values
        }

    def _build_new_request_item(self, step: Dict[str, Any]) -> Dict[str, Any]:
        """Build Postman request item for new test"""
        headers = step.get('headers', [])
        if not headers:
            headers = [{"key": "Content-Type", "value": "application/json"}]

        # Build URL
        endpoint = step.get('endpoint', '')
        if endpoint.startswith('/'):
            raw_url = "{{base_url}}" + endpoint
        elif endpoint.startswith('{{') or endpoint.startswith('http'):
            raw_url = endpoint
        else:
            raw_url = f"https://{endpoint}"

        # Append query params from step (if not already in endpoint)
        query_params = step.get('query', {})
        if query_params:
            if isinstance(query_params, list):
                query_string = '&'.join(f"{q['key']}={q['value']}" for q in query_params if q.get('key'))
            else:
                query_string = '&'.join(f"{k}={v}" for k, v in query_params.items())
            separator = '&' if '?' in raw_url else '?'
            raw_url = f"{raw_url}{separator}{query_string}"

        # Parse into Newman structured format
        url_obj = self._parse_url_for_newman(raw_url)

        item = {
            "name": step.get('request_name', 'New Request'),
            "request": {
                "method": step.get('method', 'GET'),
                "header": headers,
                "url": url_obj
            },
            "event": [{
                "listen": "test",
                "script": {
                    "type": "text/javascript",
                    "exec": ["pm.test('Status code is 2xx', function () { pm.response.to.be.success; });"]
                }
            }]
        }

        body = step.get('body')
        if body:
            item['request']['body'] = {
                "mode": "raw",
                "raw": json.dumps(body) if isinstance(body, dict) else body,
                "options": {"raw": {"language": "json"}}
            }

        return item

    def _parse_newman_report(self, report_path: str) -> List[Dict[str, Any]]:
        """Parse Newman JSON report, extract response body and assertion results."""
        with open(report_path, 'r') as f:
            report = json.load(f)

        results = []

        for execution in report.get('run', {}).get('executions', []):
            item_name = execution.get('item', {}).get('name', 'Unknown')
            item_id = execution.get('item', {}).get('id', '')

            request = execution.get('request', {})
            request_method = request.get('method', '')

            # Get RESOLVED URL (Newman builds it from parts)
            request_url_obj = request.get('url', {})
            if isinstance(request_url_obj, str):
                request_url = request_url_obj
            elif isinstance(request_url_obj, dict):
                # Build resolved URL from parts
                protocol = request_url_obj.get('protocol', 'https')
                host = '.'.join(request_url_obj.get('host', []))
                path = '/'.join(request_url_obj.get('path', []))

                request_url = f"{protocol}://{host}/{path}"

                # Add query params if present
                query = request_url_obj.get('query', [])
                if query:
                    query_str = '&'.join(
                        f"{q.get('key', '')}={q.get('value', '')}"
                        for q in query if q.get('key')
                    )
                    if query_str:
                        request_url += f"?{query_str}"
            else:
                request_url = 'N/A'

            # Request body - get RAW (with variables resolved in execution)
            request_body = ''
            body_obj = request.get('body', {})
            if body_obj:
                if isinstance(body_obj, dict):
                    request_body = body_obj.get('raw', '')
                elif isinstance(body_obj, str):
                    request_body = body_obj

            request_headers = request.get('header', [])

            response = execution.get('response', {})
            status_code = response.get('code')
            response_time = response.get('responseTime')

            # Response body
            response_body = ''
            stream = response.get('stream', {})
            if stream:
                if isinstance(stream, dict):
                    data = stream.get('data', [])
                    if data:
                        response_body = bytes(data).decode('utf-8', errors='replace')
                elif isinstance(stream, str):
                    response_body = stream

            if len(response_body) > 100000:
                response_body = response_body[:100000] + "\n... [TRUNCATED]"

            if len(response_body) > config.RESPONSE_BODY_MAX_LENGTH:
                response_body = response_body[:config.RESPONSE_BODY_MAX_LENGTH] + "\n... [TRUNCATED]"

            # Newman assertion results
            newman_assertions = []
            for assertion in execution.get('assertions', []):
                passed = assertion.get('error') is None
                newman_assertions.append({
                    'name': assertion.get('assertion'),
                    'passed': passed,
                    'error': assertion.get('error', {}).get('message') if not passed else None
                })

            results.append({
                'request_name': item_name,
                'request_id': item_id,
                'request_method': request_method,
                'request_url': request_url,
                'request_body': request_body,
                'request_headers': request_headers,
                'status_code': status_code,
                'response_time_ms': response_time,
                'response_body': response_body,
                'newman_assertions': newman_assertions
            })

        return results

    def _find_request_by_uid(
            self,
            full_collections: List[Dict[str, Any]],
            uid: str
    ) -> tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """
        Recursively find request in collections by UID.

        Returns:
            Tuple of (item, source_collection) or (None, None) if not found
        """

        def search_items(items):
            for item in items:
                if 'item' in item:
                    result = search_items(item['item'])
                    if result:
                        return result
                elif 'request' in item:
                    if item.get('uid') == uid:
                        return item
            return None

        for collection in full_collections:
            result = search_items(collection.get('item', []))
            if result:
                return result, collection

        return None, None

    def _cleanup_newman_files(self, run_id: str):
        """Clean up temporary Newman files"""
        try:
            for directory in ["data/newman_runs", "data/newman_reports"]:
                if os.path.exists(directory):
                    for f in os.listdir(directory):
                        if run_id in f:
                            os.remove(os.path.join(directory, f))
        except Exception as e:
            print(f"  Cleanup warning: {e}")

    # =========================================================================
    # LLM ASSERTION VALIDATION
    # =========================================================================

    async def _validate_assertions_with_llm(
            self,
            response_body: str,
            assertions: List[str],
            step_context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Send response + assertions to LLM for validation.
        Used for additional_assertions and new test assertions.
        """

        # Truncate large responses to avoid huge prompts
        max_length = config.LLM_VALIDATION_MAX_BODY_CHARS
        if len(response_body) > max_length:
            truncated_body = response_body[:max_length] + "\n... [TRUNCATED]"
            print(f"    Response truncated: {len(response_body)} → {max_length} chars")
        else:
            truncated_body = response_body

        prompt = f"""
            You are validating API test assertions against an actual response.
            
            REQUEST: {step_context.get('request_name')}
            HTTP STATUS CODE: {step_context.get('http_status_code', 'N/A')}
            RESPONSE BODY:
            {truncated_body}
            
            ASSERTIONS TO VALIDATE:
            {json.dumps(assertions, indent=2)}
            
            VALIDATION RULES:
            - **Status Code Checks**: Use the provided HTTP STATUS CODE.
            
            - **"Response indicates error"**: PASSES if:
              a) Status code is 4xx or 5xx, OR
              b) Response body contains **explicit failure indicators**.
                 - **Error Containers**: Keys like "error", "errors", "exception" where the value is **TRUTHY** (not null, not empty).
                 - **Status Flags**: Keys like "status", "responseCode", "result" where the value indicates failure (e.g., "Failed", "Failure", "Error").
                 - **Success Flags**: Key like "success" where the value is `false`.
              *CRITICAL*: Ignore the word "error" if it appears inside a natural language sentence (e.g., "comment": "I made an error").
            
            - **"Response indicates success"**: PASSES if status is 2xx AND no explicit failure indicators are found.
            
            - **Field Search Strategy**:
              1. **First**: Try the exact JSON path. If it exists, use it.
              2. **Fallback**: If exact match doesn't exist, apply smart search:
                 - **Dot Notation**: "entity.field" → search for "field" within "entity" object. Use prefix as context hint.
                 - **Compound camelCase**: "entityNameID" → split by capitals ("entity", "Name", "ID"), search for final part ("id") inside object matching earlier parts ("entityName").
              3. **Context Validation**: Ensure the found field logically corresponds to the asserted entity (e.g., if checking for a *Survey ID*, do not accept a *User ID* found elsewhere).
              4. **Ignore Wrappers**: If searching for a generic key (like "id"), ignore metadata/header wrappers (e.g., "RequestHeader", "metadata", "pagination"). Look for the field within the *actual record* returned.
              5. **No Suffix Matching**: Do NOT accept keys that merely *end* with the search term (e.g., do NOT accept "traceId" or "requestId" when asked for "id"). The key name must be exact.
              6. **Arrays**: Search inside arrays. "Response contains id" passes if any object in an array has an "id" field with a meaningful value.
            
            - **Field Value Checks**: 
              - Verify the value matches the assertion (e.g., "status is Active" -> find "status" key, check if value is "Active").
              - **Case Sensitivity**: Value comparisons are case-insensitive (e.g., "Active" matches "active", "ACTIVE").
            
            - **Null/Empty Fields**: "Response contains X" FAILS if X exists but is null, empty string, or empty array. The field must have a meaningful value.
                        
            Return ONLY valid JSON:
            {{
                "all_passed": true/false,
                "validations": [
                    {{"assertion": "the assertion text", "passed": true/false, "reason": "brief explanation"}}
                ]
            }}
            """

        max_retries = config.LLM_VALIDATION_MAX_RETRIES
        for attempt in range(max_retries):
            try:
                # Use ASYNC with timeout
                response = await asyncio.wait_for(
                    asyncio.to_thread(
                        self.provider.generate,
                        prompt,
                        True  # json_output
                    ),
                    timeout=config.LLM_VALIDATION_TIMEOUT
                )

                self.token_tracker.track(response, "assertion")

                if response.text:
                    return self._parse_json_response(response.text)

                return {"all_passed": False, "error": "Empty LLM response", "validations": []}


            except asyncio.TimeoutError:
                if attempt < max_retries - 1:
                    print(f"    LLM validation timed out, retrying in 5s...")
                    await asyncio.sleep(5)
                    continue
                print(f"    LLM validation timed out after {max_retries} attempts")
                return {
                    "all_passed": False,
                    "error": "timeout",
                    "validations": [
                        {"assertion": a, "passed": False, "reason": "LLM validation timed out"}
                        for a in assertions
                    ]
                }

            except Exception as e:
                print(f"    LLM validation error: {e}")
                return {"all_passed": False, "error": str(e), "validations": []}

    def _format_jira_report(
            self,
            plan: Dict[str, Any],
            results: List[Dict[str, Any]],
            ticket_key: str,
            collection_names: List[str],
            status: str = '',
            status_reason: str = '',
            newman_duration_ms: float = 0,
            planning_duration_s: float = 0,
            validation_duration_s: float = 0,
            wall_time_s: float = 0
    ) -> str:
        """Format execution results for JIRA output"""

        # Calculate stats
        executed = len(results)
        passed = sum(1 for r in results if r.get('passed'))
        failed = sum(1 for r in results if not r.get('passed'))
        total_steps = len(plan.get('steps', []))
        not_executed = total_steps - executed

        if status == 'passed_full':
            status_text = "✓ PASSED (full coverage)"
        elif status == 'passed_partial':
            skipped_count = len(plan.get('skipped_test_cases', []))
            covered = plan.get('test_cases_covered', '?')
            total = plan.get('total_test_cases_from_strategy', '?')
            status_text = f"✓ PASSED (partial coverage — {covered}/{total} test cases, {skipped_count} skipped)"
        else:
            status_text = "✗ FAILED"

        # Count steps by type
        steps_by_type = {"setup": [], "test": [], "teardown": []}
        for step in plan.get('steps', []):
            step_type = step.get('type', 'test').lower()
            steps_by_type.get(step_type, steps_by_type['test']).append(step)

        setup_count = len(steps_by_type['setup'])
        test_count = len(steps_by_type['test'])
        teardown_count = len(steps_by_type['teardown'])

        # Header
        lines = [
            "=" * 60,
            f"TEST EXECUTION REPORT: {ticket_key}",
            "=" * 60,
            f"Status: {status_text}",
            f"Executed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Total Duration: {wall_time_s:.1f}s",
            f"Collection: {', '.join(collection_names)}",
            "",
            "PLAN SUMMARY",
            "-" * 60,
            f"Plan: {plan.get('summary', 'N/A')}",
            f"Test Cases: {plan.get('test_cases_covered', 'N/A')} covered, {plan.get('test_cases_skipped', 0)} skipped",
            f"Steps: {total_steps} total ({setup_count} setup, {test_count} test, {teardown_count} teardown)",
            f"Result: {passed} passed, {failed} failed" + (
                f", {not_executed} not executed" if not_executed > 0 else ""),
        ]

        # Format each section
        for section_type, section_name in [("setup", "SETUP"), ("test", "TEST"), ("teardown", "TEARDOWN")]:
            section_steps = steps_by_type[section_type]
            if not section_steps:
                continue

            lines.append("")
            lines.append("-" * 60)
            lines.append(f"{section_name} ({len(section_steps)} steps)")
            lines.append("-" * 60)

            for step in section_steps:
                step_id = step.get('step_id')
                request_name = step.get('request_name', 'Unknown')
                result = next((r for r in results if r.get('step_id') == step_id), None)

                # Determine status icon
                if result is None:
                    status_icon = "○"
                    status_suffix = "(not executed)"
                elif result.get('passed') is None:
                    status_icon = "⚠"
                    status_suffix = "(not validated)"
                elif result.get('passed'):
                    status_icon = "✓"
                    status_suffix = ""
                elif section_type == 'teardown':
                    status_icon = "○"
                    status_suffix = "(cleanup failed - ignored)"
                else:
                    status_icon = "✗"
                    status_suffix = "FAILED"

                lines.append("")
                lines.append(f"[Step {step_id}] {request_name} {status_icon} {status_suffix}".strip())

                # Step metadata
                test_type = step.get('test_type', 'existing')
                if step.get('override'):
                    test_type += " + override"
                lines.append(f"  Type: {test_type}")
                if step.get('test_type') != 'new':
                    lines.append(f"  Folder: {step.get('folder_path', 'N/A')}")
                    lines.append(f"  UID: {step.get('postman_uid', 'N/A')}")
                else:
                    step_headers = step.get('headers', [])
                    if step_headers:
                        header_str = ', '.join(f"{h['key']}: {h['value']}" for h in step_headers)
                        lines.append(f"  Headers: {header_str}")
                lines.append(f"  Reason: {step.get('reason', 'N/A')}")

                # Show override if present
                if step.get('override'):
                    override_str = json.dumps(step['override'], separators=(',', ':'))
                    if len(override_str) > config.RESPONSE_PREVIEW_LENGTH:
                        override_str = override_str[:config.RESPONSE_PREVIEW_LENGTH] + "..."
                    lines.append(f"  Override: {override_str}")

                # Show assertions config (what we're checking)
                if step.get('additional_assertions'):
                    lines.append(f"  Additional Assertions: {', '.join(step['additional_assertions'])}")
                if step.get('assertions'):
                    lines.append(f"  Assertions: {', '.join(step['assertions'])}")

                # Request/Response details
                if result:
                    method = result.get('request_method', 'POST')
                    url = result.get('request_url', 'N/A')
                    status_code = result.get('status_code', 'N/A')
                    response_time = result.get('response_time_ms', 0)

                    lines.append("")
                    lines.append(f"  {method} {url} → {status_code} ({response_time}ms)")

                    # Body (truncate for readability)
                    body = result.get('request_body', '')
                    if body:
                        body_preview = body[:config.RESPONSE_PREVIEW_LENGTH] + "..." if len(
                            body) > config.RESPONSE_PREVIEW_LENGTH else body
                        body_preview = ' '.join(body_preview.split())
                        lines.append(f"  Body: {redact_secrets(body_preview)}")

                    # Response (truncate for readability)
                    response = result.get('response_body', '')
                    if response:
                        response_preview = response[:config.RESPONSE_PREVIEW_LENGTH] + "..." if len(
                            response) > config.RESPONSE_PREVIEW_LENGTH else response
                        response_preview = ' '.join(response_preview.split())
                        lines.append(f"  Response: {redact_secrets(response_preview)}")

                    # Newman assertions
                    newman_assertions = result.get('newman_assertions', [])
                    if newman_assertions:
                        lines.append("")
                        for a in newman_assertions:
                            icon = "✓" if a.get('passed') else "✗"
                            lines.append(f"  {icon} {a.get('name')}")
                            if not a.get('passed') and a.get('error'):
                                lines.append(f"    → {a.get('error')}")

                    # LLM validations
                    llm_validations = result.get('llm_validations', [])
                    if llm_validations:
                        lines.append("")
                        lines.append("  LLM Validation:")
                        for v in llm_validations:
                            icon = "✓" if v.get('passed') else "✗"
                            lines.append(f"  {icon} {v.get('assertion')}")
                            if v.get('reason'):
                                lines.append(f"    → {v.get('reason')}")

                else:
                    lines.append("")
                    lines.append("  (not executed)")

        # Skipped test cases
        skipped = plan.get('skipped_test_cases', [])
        if skipped:
            lines.append("")
            lines.append("-" * 60)
            lines.append(f"SKIPPED TEST CASES ({len(skipped)})")
            lines.append("-" * 60)
            for s in skipped:
                lines.append(f"  - {s.get('title', 'Unknown')}")
                lines.append(f"    Reason: {s.get('reason', 'N/A')}")

        # Unresolved variables
        unresolved = plan.get('unresolved_variables', [])
        if unresolved:
            lines.append("")
            lines.append("-" * 60)
            lines.append("UNRESOLVED VARIABLES")
            lines.append("-" * 60)
            for v in unresolved:
                lines.append(f"  - {v}")

        # Notes
        notes = plan.get('notes', '')
        if notes:
            lines.append("")
            lines.append("-" * 60)
            lines.append("NOTES")
            lines.append("-" * 60)
            lines.append(f"  {notes}")

        # Footer
        lines.append("")
        lines.append("-" * 60)
        if hasattr(self, 'token_tracker'):
            tokens = self.token_tracker.summary()
            lines.append(f"LLM Usage: {tokens['llm_calls']} calls, {tokens['total_tokens']:,} tokens")
        lines.append(f"Planning Duration: {planning_duration_s:.1f}s")
        lines.append(f"Newman Duration: {newman_duration_ms / 1000:.1f}s")
        lines.append(f"Validation Duration: {validation_duration_s:.1f}s")
        lines.append(f"Total Duration: {wall_time_s:.1f}s")
        lines.append("=" * 60)

        return "\n".join(lines)

    def _format_planning_failure_report(
            self,
            plan: Dict[str, Any],
            ticket_key: str,
            collection_names: List[str],
            planning_duration_s: float = 0
    ) -> str:
        """Format planning failure report for JIRA"""

        failure_reason = plan.get('_failure_reason', 'Unknown planning failure')
        unresolved = plan.get('_unresolved_details', [])
        steps = plan.get('steps', [])

        lines = [
            "=" * 60,
            f"TEST EXECUTION REPORT: {ticket_key}",
            "=" * 60,
            f"Status: ✗ PLANNING FAILED",
            f"Executed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Collection: {', '.join(collection_names)}",
            "",
            "FAILURE REASON",
            "-" * 60,
            f"  {failure_reason}",
        ]

        # Unresolved variables detail
        if unresolved:
            lines.append("")
            lines.append("UNRESOLVED VARIABLES")
            lines.append("-" * 60)

            # Group by variable
            by_variable = {}
            for item in unresolved:
                var = item['variable']
                if var not in by_variable:
                    by_variable[var] = []
                by_variable[var].append(f"Step {item['step_id']}: {item['request_name']}")

            for var, needed_by in by_variable.items():
                lines.append(f"  - {var}")
                for step_ref in needed_by:
                    lines.append(f"    Needed by {step_ref}")

        # Plan summary
        if steps:
            lines.append("")
            lines.append(f"PLANNED STEPS (not executed)")
            lines.append("-" * 60)

            # Build set of steps with unresolved variables for marking
            unresolved_step_ids = {item['step_id'] for item in unresolved} if unresolved else set()

            for step in steps:
                step_id = step.get('step_id')
                step_type = step.get('type', 'test').upper()
                request_name = step.get('request_name', 'Unknown')
                folder_path = step.get('folder_path', '')

                marker = " ⚠ (has unresolved variables)" if step_id in unresolved_step_ids else ""

                lines.append("")
                lines.append(f"[Step {step_id}] {step_type}: {request_name}{marker}")
                if folder_path:
                    lines.append(f"  Folder: {folder_path}")

                test_type = step.get('test_type', 'existing')
                if step.get('override'):
                    test_type += " + override"
                lines.append(f"  Type: {test_type}")

                reason = step.get('reason', '')
                if reason:
                    lines.append(f"  Reason: {reason}")

                assertions = step.get('assertions') or step.get('additional_assertions')
                if assertions:
                    lines.append(f"  Assertions: {', '.join(assertions)}")

        # Skipped test cases
        skipped = plan.get('skipped_test_cases', [])
        if skipped:
            lines.append("")
            lines.append("-" * 60)
            lines.append(f"SKIPPED TEST CASES ({len(skipped)})")
            lines.append("-" * 60)
            for s in skipped:
                lines.append(f"  - {s.get('title', 'Unknown')}")
                lines.append(f"    Reason: {s.get('reason', 'N/A')}")

        # Footer
        lines.append("")
        lines.append("-" * 60)
        if hasattr(self, 'token_tracker'):
            tokens = self.token_tracker.summary()
            lines.append(f"LLM Usage: {tokens['llm_calls']} calls, {tokens['total_tokens']:,} tokens")
        lines.append(f"Planning Duration: {planning_duration_s:.1f}s")
        lines.append("=" * 60)

        return "\n".join(lines)

    def _load_and_merge_collections(self, collection_names: List[str]) -> Optional[Dict[str, Any]]:
        """
        Load and merge data from multiple Postman collections.

        Returns:
            Dict with 'requests_data', 'env_data', 'full_collections' or None if failed
        """
        all_requests = []  # Flat list of request metadata (from requests.json)
        all_variable_keys = set()  # Variable names for validation (env + collection keys)
        all_collection_variables = {}  # Collection variable key:value pairs (base URLs, config)
        full_collections = []  # Full Postman collection JSON (for Newman execution + body lookup)
        env_data = None  # Environment JSON (runtime variables — tokens, IDs)

        for collection_name in collection_names:
            collection_dir = f"{config.POSTMAN_COLLECTION_OUTPUT_DIR}/{collection_name}"

            # Load requests.json
            requests_path = f"{collection_dir}/requests.json"
            if not os.path.exists(requests_path):
                print(f"  ERROR: {requests_path} not found")
                return None

            try:
                with open(requests_path, 'r') as f:
                    requests_json = json.load(f)
            except Exception as e:
                print(f"  ERROR: Failed to load {requests_path}: {e}")
                return None

            requests_list = requests_json.get('requests', [])

            # Tag each request with its source collection
            for req in requests_list:
                req['_source_collection'] = collection_name

            all_requests.extend(requests_list)

            # Collect variable keys only
            all_variable_keys.update(requests_json.get('variables', {}).keys())
            all_collection_variables.update(requests_json.get('variables', {}))

            print(f"    {collection_name}: {len(requests_list)} requests")

            # Load collection.json
            collection_path = f"{collection_dir}/collection.json"
            if not os.path.exists(collection_path):
                print(f"  ERROR: {collection_path} not found")
                return None

            try:
                with open(collection_path, 'r') as f:
                    full_collection = json.load(f)
                    full_collection['_source_collection'] = collection_name
                    full_collections.append(full_collection)
            except Exception as e:
                print(f"  ERROR: Failed to load {collection_path}: {e}")
                return None

            # Load and merge environment.json
            env_path = f"{collection_dir}/environment.json"
            if os.path.exists(env_path):
                try:
                    with open(env_path, 'r') as f:
                        collection_env = json.load(f)

                    if env_data is None:
                        env_data = collection_env
                        print(f"    Environment: {collection_env.get('name', 'Unknown')}")
                    else:
                        # Merge values from this environment
                        existing_keys = {v['key'] for v in env_data.get('values', [])}
                        for val in collection_env.get('values', []):
                            if val.get('key') not in existing_keys:
                                env_data['values'].append(val)
                        print(f"    + Environment: {collection_env.get('name', 'Unknown')}")
                except Exception as e:
                    print(f"    WARNING: Failed to load {env_path}: {e}")

        if not all_requests:
            print("  ERROR: No requests loaded")
            return None

        if env_data is None:
            print("  WARNING: No environment.json found, using empty")
            env_data = {}

        return {
            'requests_data': {
                'requests': all_requests,
                'variable_keys': list(all_variable_keys),
                'collection_variables': all_collection_variables
            },
            'env_data': env_data,
            'full_collections': full_collections
        }

    def _apply_override(self, item: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply override to existing request item.
        """
        if not override:
            return item

        # Deep copy to avoid mutating original
        item = json.loads(json.dumps(item))
        request = item.get('request', {})

        # Override body - MERGE override fields into original body
        # 1. Parse original body (replace {{vars}} with placeholders to make valid JSON)
        # 2. Deep merge LLM's changes into parsed original (only changed fields overwritten)
        # 3. Convert back to string and restore {{vars}} with correct quoting
        if 'body' in override:
            original_body = request.get('body', {})
            original_raw = original_body.get('raw', '') if isinstance(original_body, dict) else ''

            if original_raw:
                # Parse original — replaces {{vars}} with placeholders, records quoting
                original_parsed, var_map = self._parse_postman_body(original_raw)

                if original_parsed is None:
                    return None

                # Merge — only LLM's fields overwrite, everything else preserved
                merged = self._deep_merge(original_parsed, override['body'])

                # Restore — put {{vars}} back with original quoting (quoted vs unquoted)
                json_str = json.dumps(merged, indent=2)
                json_str = self._restore_variables(json_str, var_map, original_parsed, merged)

                request['body'] = {
                    'mode': 'raw',
                    'raw': json_str,
                    'options': {'raw': {'language': 'json'}}
                }
            else:
                # No original body exists — use LLM's override as full body
                request['body'] = {
                    'mode': 'raw',
                    'raw': json.dumps(override['body'], indent=2),
                    'options': {'raw': {'language': 'json'}}
                }

        # Override query parameters (list format: [{"key": "...", "value": "..."}])
        if 'query' in override:
            url_obj = request.get('url', {})
            if isinstance(url_obj, str):
                url_obj = {'raw': url_obj}

            existing_query = {}
            for q in url_obj.get('query', []):
                if isinstance(q, dict) and 'key' in q:
                    existing_query[q['key']] = q

            for q in override['query']:
                if isinstance(q, dict) and 'key' in q:
                    existing_query[q['key']] = {'key': q['key'], 'value': str(q.get('value', ''))}

            url_obj['query'] = list(existing_query.values())
            request['url'] = url_obj

        # Override headers (list format: [{"key": "...", "value": "..."}])
        if 'headers' in override:
            existing_headers = {}
            for h in request.get('header', []):
                if isinstance(h, dict) and 'key' in h:
                    existing_headers[h['key']] = h

            for h in override['headers']:
                if isinstance(h, dict) and 'key' in h:
                    existing_headers[h['key']] = {'key': h['key'], 'value': str(h.get('value', ''))}
            request['header'] = list(existing_headers.values())

        # --- Override URL / Path ---
        if 'url' in override or 'path' in override:
            url_obj = request.get('url', {})
            raw_url = url_obj if isinstance(url_obj, str) else url_obj.get('raw', '')

            if 'url' in override:
                new_raw_url = override['url']
            else:
                # Handle 'path' override by replacing everything after the host
                new_path = override['path']
                if not new_path.startswith('/'):
                    new_path = '/' + new_path

                if raw_url.startswith('http'):
                    base = '/'.join(raw_url.split('/')[:3])  # e.g., https://api.host.com
                elif raw_url.startswith('{{'):
                    base = raw_url.split('/')[0]  # e.g., {{base_url}}
                else:
                    base = ''

                new_raw_url = base + new_path
                # Preserve original query params if not explicitly overwritten in the new path
                if '?' in raw_url and '?' not in new_path:
                    original_query = raw_url.split('?', 1)[1]
                    new_raw_url = f"{new_raw_url}?{original_query}"

            # Use our existing URL parser to structure it correctly for Newman
            request['url'] = self._parse_url_for_newman(new_raw_url)

            # Wipe out Postman's specific path variables array (/:id) to prevent conflicts
            if isinstance(request['url'], dict) and 'variable' in request['url']:
                del request['url']['variable']

        # Filter test scripts - keep variable extraction, remove assertions
        filtered_events = []
        for event in item.get('event', []):
            filtered = self._filter_test_script(event)
            if filtered:
                filtered_events.append(filtered)
        item['event'] = filtered_events

        item['request'] = request
        return item

    def _filter_test_script(self, event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Keep variable extraction lines (pm.environment.set, etc.), remove assertion lines (pm.test).
        Returns None if no lines remain.
        """
        # Keep non-test events (like prerequest)
        if event.get('listen') != 'test':
            return event

        script = event.get('script', {})
        exec_lines = script.get('exec', [])

        if not exec_lines:
            return None

        # Keep lines that set variables or support variable extraction
        filtered_lines = []
        for line in exec_lines:
            # Keep variable setting
            if any(setter in line for setter in [
                'pm.environment.set',
                'pm.collectionVariables.set',
                'pm.globals.set',
                'pm.variables.set'
            ]):
                filtered_lines.append(line)
            # Keep supporting lines (variable declarations, JSON parsing)
            elif any(keyword in line for keyword in [
                'var ',
                'let ',
                'const ',
                'JSON.parse',
                'pm.response.json',
                'responseBody'
            ]):
                filtered_lines.append(line)

        if not filtered_lines:
            return None

        return {
            'listen': 'test',
            'script': {
                'type': 'text/javascript',
                'exec': filtered_lines
            }
        }

    def _execute_planning_tool(
            self,
            func_name: str,
            args: Dict[str, Any],
            full_collections: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Execute a planning tool call.

        Args:
            func_name: Name of the tool
            args: Tool arguments
            full_collections: List of full Postman collections for body lookup

        Returns:
            Tool result dict
        """
        if func_name == "get_request_body":
            request_body = self._get_request_body(args.get("postman_uid", ""), full_collections)
            print(f"    Full result: {json.dumps(request_body, indent=2)}")
            return self._get_request_body(args.get("postman_uid", ""), full_collections)
        else:
            return {"error": f"Unknown tool: {func_name}"}

    def _get_request_body(
            self,
            postman_uid: str,
            full_collections: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Fetch the complete request body from a Postman request by UID.

        Args:
            postman_uid: The UID of the request
            full_collections: List of full Postman collections

        Returns:
            Dict with body content or error
        """
        if not postman_uid:
            return {"error": "postman_uid is required"}

        item, collection = self._find_request_by_uid(full_collections, postman_uid)

        if not item:
            return {"error": f"Request not found with UID: {postman_uid}"}

        request = item.get('request', {})
        body = request.get('body', {})

        if not body:
            return {
                "request_name": item.get('name', 'Unknown'),
                "body": None,
                "note": "This request has no body"
            }

        mode = body.get('mode')

        if mode == 'raw':
            raw_body = body.get('raw', '')
            # Try to parse as JSON for cleaner output
            try:
                parsed = json.loads(raw_body)
                return {
                    "request_name": item.get('name', 'Unknown'),
                    "body": parsed,
                    "mode": "raw/json"
                }
            except json.JSONDecodeError:
                return {
                    "request_name": item.get('name', 'Unknown'),
                    "body": raw_body,
                    "mode": "raw/text"
                }

        elif mode == 'urlencoded':
            params = body.get('urlencoded', [])
            return {
                "request_name": item.get('name', 'Unknown'),
                "body": {p.get('key'): p.get('value') for p in params if p.get('key')},
                "mode": "urlencoded"
            }

        elif mode == 'formdata':
            params = body.get('formdata', [])
            return {
                "request_name": item.get('name', 'Unknown'),
                "body": {p.get('key'): p.get('value') for p in params if p.get('key')},
                "mode": "formdata"
            }

        else:
            return {
                "request_name": item.get('name', 'Unknown'),
                "body": body,
                "mode": mode or "unknown"
            }

    async def _validate_custom_requests(
            self,
            steps_to_validate: List[Dict[str, Any]],
            full_collections: List[Dict[str, Any]],
            ticket_context: Dict[str, Any],
            available_vars: List[str]
    ) -> Dict[str, Any]:
        """
        Validate override and new requests with LLM judge.

        Args:
            steps_to_validate: Steps with override or test_type='new'
            full_collections: Full Postman collections for body lookup
            ticket_context: JIRA ticket info
            available_vars: List of available environment/collection variables

        Returns:
            Dict with 'approved', 'steps', 'summary'
        """

        # Build original requests for override comparison
        original_requests = {}
        for step in steps_to_validate:
            if step.get('override') and step.get('postman_uid'):
                body_result = self._get_request_body(step['postman_uid'], full_collections)
                original_requests[step['step_id']] = body_result

        # Clean ticket context
        clean_context = {k: v for k, v in ticket_context.items() if k not in _EXCLUDED_FOR_LLM}

        judge_prompt = f"""
            You are an API test plan judge. Validate that custom requests are correctly constructed before execution.

            ## WHAT YOU ARE VALIDATING
            The planner has created requests that either:
            - OVERRIDE an existing Postman request (modify values in a known working request)
            - NEW request (create a request that doesn't exist in Postman)

            How overrides are merged with the original body during execution:
            - SCALAR fields (string, number, boolean): Override value replaces original value
            - DICT fields: Deep merged — only changed fields overwrite, unchanged fields preserved automatically
            - ARRAY fields: Replaced entirely — override array REPLACES original array completely. No elements or fields from the original array are preserved.

            Your job: Ensure the proposed requests will produce valid API calls that the backend will accept. Check field names, values, structure, and completeness.

            ## ORIGINAL REQUESTS FROM POSTMAN
            These are the original request bodies that overrides are based on (only for OVERRIDE requests):
            {json.dumps(original_requests, indent=2)}

            ## PROPOSED CUSTOM REQUESTS
            {json.dumps(steps_to_validate, indent=2)}

            ## JIRA TICKET
            {json.dumps(clean_context, indent=2)}

            ## AVAILABLE VARIABLES
            Environment variables and variables set by previous steps:
            {json.dumps(available_vars, indent=2)}

            ## VALIDATION CHECKLIST (FAIL IF ANY ARE VIOLATED)

            **1. Array Completeness Check**
            - For every ARRAY in the override, compare against the original body
            - Does the override array have fewer elements than the original?
            - Does any element have fewer fields than the corresponding original element?
            - FAIL if elements or fields are missing (arrays are replaced entirely, not merged)

            **2. Field Name Check**
            - Walk the override structure at every nesting level
            - At each level, every key must exist at the same path in the original body
            - Example: override has {{"a": {{"b": "new"}}}} — verify "a" exists in original AND "b" exists inside "a" in original
            - FAIL if any key at any level does not exist in the original at the same path
            - Exception: JIRA ticket explicitly documents an API field name change

            **3. Reference Value Check**
            - Look at all values in the override that appear to be identifiers — fields whose names suggest they reference a specific entity (e.g., names containing "id", "uid", "key", "code", "token")
            - FAIL if these values are invented (not found in: original body, available variables, or JIRA ticket)
            - Do NOT accept identifier values from the test strategy — these are often placeholders
            - Valid formats: {{{{variableName}}}}, values copied from the original body, values explicitly stated in the JIRA ticket

            **4. Variable Existence Check**
            - All {{{{variables}}}} used in the override must exist in the available variables list
            - FAIL if any variable is not in the list
            - Exception: Variables starting with $ (e.g., {{{{$timestamp}}}}) are Postman built-in dynamic variables and are always valid

            ## FILTER STRUCTURES

            IF the request contains filter/search sections:
            - Filter identifier = specifies WHICH field to filter on (e.g., the "name" field)
            - Search value = specifies WHAT to search for (e.g., the "values" field)

            Rules:
            - NEVER change the filter identifier - the backend has a predefined list of allowed filters, invalid identifiers cause errors
            - Exception: JIRA ticket explicitly specifies a different filter field
            - Search value can be changed based on what JIRA ticket requires to test

            NEW requests:
            - Only allowed if JIRA TICKET contains API documentation or explicit endpoint specification
            - Cannot invent endpoints based on assumptions
            - All {{{{variables}}}} must exist in available variables listed above

            ## OUTPUT
            Return ONLY valid JSON:
            {{
                "approved": true/false,
                "steps": [
                    {{
                        "step_id": 1,
                        "approved": true/false,
                        "issues": [],
                        "suggestion": ""
                    }}
                ],
                "summary": "Feedback for planner if rejected"
            }}
            """

        try:
            response = self.provider.generate(judge_prompt, json_output=True)
            self.token_tracker.track(response, "judge")

            if response.text:
                result = self._parse_json_response(response.text)
                if result:
                    return result

            return {"approved": False, "steps": [], "summary": "Judge returned empty response"}

        except LLMRateLimitError:
            print(f"  Judge rate limited")
            return {"approved": False, "steps": [], "summary": "Judge rate limited"}
        except Exception as e:
            print(f"  Judge validation error: {e}")
            return {"approved": False, "steps": [], "summary": f"Judge error: {str(e)}"}

    def _build_judge_retry_prompt(self, validation: Dict[str, Any], attempt: int) -> str:
        """Build retry prompt from judge feedback"""

        issues_text = ""
        for step in validation.get('steps', []):
            if not step.get('approved'):
                issues_text += f"\nStep {step['step_id']}:\n"
                for issue in step.get('issues', []):
                    issues_text += f"  - {issue}\n"
                if step.get('suggestion'):
                    issues_text += f"  Suggestion: {step['suggestion']}\n"

        retry_prompt = f"""
    
            ## ATTEMPT {attempt} - JUDGE VALIDATION FAILED
            
            Your plan was rejected by the validation judge:
            {issues_text}
            
            Summary: {validation.get('summary', 'No summary')}
            
            Fix these issues:
            - For OVERRIDE: Use exact field names from the original Postman request, only change values
            - For NEW: Only create if JIRA TICKET has explicit API documentation
            - Ensure all variables exist or are set by previous steps
            
            Regenerate the plan with corrections.
            """

        return retry_prompt

    def _parse_postman_body(self, raw_body):
        """
        Robustly replace {{variables}} with placeholders to allow JSON parsing.
        Uses a state machine to handle variables inside strings, escaped strings, and raw values.
        """
        # Strip JS-style line comments first
        cleaned_lines = []
        for line in raw_body.split('\n'):
            stripped = line.lstrip()
            if not stripped.startswith('//'):
                cleaned_lines.append(line)
        text = '\n'.join(cleaned_lines)

        var_map = {}
        counter = 0
        result_chunks = []
        i = 0
        n = len(text)

        in_string = False
        is_escaped = False

        while i < n:
            char = text[i]

            if in_string:
                # --- INSIDE STRING STATE ---

                if is_escaped:
                    is_escaped = False
                    result_chunks.append(char)
                    i += 1
                    continue

                if char == '\\':
                    is_escaped = True
                    result_chunks.append(char)
                    i += 1
                    continue

                if char == '"':
                    in_string = False
                    result_chunks.append(char)
                    i += 1
                    continue

                if char == '{' and i + 1 < n and text[i + 1] == '{':
                    end_pos = text.find('}}', i)
                    if end_pos != -1:
                        full_var = text[i:end_pos + 2]
                        key = f'__PMVAR_{counter}__'
                        counter += 1
                        var_map[key] = {'var': full_var, 'quoted': True}
                        result_chunks.append(key)
                        i = end_pos + 2
                        continue

                result_chunks.append(char)
                i += 1

            else:
                # --- OUTSIDE STRING STATE ---

                if char == '"':
                    in_string = True
                    result_chunks.append(char)
                    i += 1
                    continue

                if char == '{' and i + 1 < n and text[i + 1] == '{':
                    end_pos = text.find('}}', i)
                    if end_pos != -1:
                        full_var = text[i:end_pos + 2]
                        key = f'__PMVAR_{counter}__'
                        counter += 1
                        var_map[key] = {'var': full_var, 'quoted': False}
                        result_chunks.append(f'"{key}"')
                        i = end_pos + 2
                        continue

                result_chunks.append(char)
                i += 1

        parseable = "".join(result_chunks)

        try:
            parsed = json.loads(parseable)
            return parsed, var_map
        except json.JSONDecodeError as e:
            print(f"    ERROR: Failed to parse original body: {e}")
            return None, None

    def _deep_merge(self, base, override):
        """Merge override into base. Dicts merge recursively, everything else replaces."""
        result = base.copy()
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        return result

    def _restore_variables(self, json_str, var_map, original_parsed, merged_parsed):
        """Restore {{variables}} with correct quoting after merge."""

        # Case 1: Surviving placeholders (LLM didn't touch these fields)
        for placeholder, info in var_map.items():
            if placeholder not in json_str:
                continue
            if info['quoted']:
                json_str = json_str.replace(placeholder, info['var'])
            else:
                json_str = json_str.replace(f'"{placeholder}"', info['var'])

        # Case 2: LLM replaced variable with different variable
        replaced = self._find_replaced_vars(original_parsed, merged_parsed, var_map)
        for new_var, was_quoted in replaced.items():
            if not was_quoted:
                json_str = json_str.replace(f'"{new_var}"', new_var)

        return json_str

    def _find_replaced_vars(self, original, merged, var_map):
        """Walk both dicts, find fields where placeholder was replaced by new {{var}}."""
        result = {}

        if isinstance(original, dict) and isinstance(merged, dict):
            for key in merged:
                if key not in original:
                    continue
                result.update(self._find_replaced_vars(original[key], merged[key], var_map))

        elif isinstance(original, list) and isinstance(merged, list):
            for i in range(min(len(original), len(merged))):
                result.update(self._find_replaced_vars(original[i], merged[i], var_map))

        elif isinstance(original, str) and original in var_map:
            if isinstance(merged, str) and '{{' in merged:
                result[merged] = var_map[original]['quoted']

        return result

    def _parse_url_for_newman(self, raw_url):
        """Parse a raw URL string into Newman's structured URL format.

        Handles:
        - {{variable}}/path?query → host as variable
        - https://host.com/path?query → protocol + host + path
        - /path?query → relative path only
        """
        # Split query string
        if '?' in raw_url:
            url_part, query_string = raw_url.split('?', 1)
        else:
            url_part, query_string = raw_url, ''

        # Parse query params
        query = []
        if query_string:
            for param in query_string.split('&'):
                if '=' in param:
                    key, value = param.split('=', 1)
                    query.append({"key": key, "value": value})
                else:
                    query.append({"key": param, "value": ""})

        # Parse host and path
        protocol = None
        host = []
        path = []

        if url_part.startswith('http://') or url_part.startswith('https://'):
            # Full URL: https://api.example.com/v3/path
            protocol = 'https' if url_part.startswith('https') else 'http'
            without_protocol = url_part.split('://', 1)[1]
            parts = without_protocol.split('/')
            host = parts[0].split('.')  # ["api", "example", "com"]
            path = [p for p in parts[1:] if p]

        elif url_part.startswith('{{'):
            # Variable URL: {{surveyExternalUrl}}/v3/survey-results
            parts = url_part.split('/')
            host = [parts[0]]  # ["{{surveyExternalUrl}}"]
            path = [p for p in parts[1:] if p]

        else:
            # Relative path: /v3/survey-results
            path = [p for p in url_part.split('/') if p]

        result = {
            "raw": raw_url,
            "host": host,
            "path": path,
        }
        if protocol:
            result["protocol"] = protocol
        if query:
            result["query"] = query

        return result