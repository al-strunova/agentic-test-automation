import json


def build_test_strategy_prompt(ticket_data, replan_context=None):
    """Build prompt for test strategy generation"""

    prompt = f"""
    You are a QA automation expert. Analyze this JIRA ticket and generate test cases.

    IMPORTANT: Before creating test cases, you MUST search for existing tests to avoid duplication.

    # TICKET
    Key: {ticket_data['key']}
    Project: {ticket_data['project']}
    Type: {ticket_data['issue_type']}
    Priority: {ticket_data['priority']}
    Status: {ticket_data['status']}
    
    Summary: {ticket_data['summary']}
    
    Description:
    {ticket_data['description']} 
    """

    # Add optional fields only if present
    if ticket_data['release']:
        prompt += f"\nRelease: {ticket_data['release']}"

    if ticket_data['components']:
        prompt += f"\nComponents: {ticket_data['components']}"

    if ticket_data['labels']:
        prompt += f"\nLabels: {ticket_data['labels']}"

    if ticket_data['linked_issues']:
        prompt += f"\nLinked Issues:\n{ticket_data['linked_issues']}"

    if ticket_data['reporter_source']:
        prompt += f"\nReporter Source: {ticket_data['reporter_source']}"

    if ticket_data.get('comments'):
        prompt += f"\n\nRecent Comments (from source ticket):\n{ticket_data['comments']}"

    if replan_context:
        prompt += build_replan_context_prompt(replan_context)

    # Simple instructions
    prompt += """

    # WORKFLOW

    Step 1: Determine Test Type
    Determine the testing scope based on the layer and root cause of the fix:

    Choose "manual_only" when the fix is purely client-side or cosmetic:
    - The fix is strictly in the UI/frontend layer (e.g., Angular, React, CSS).
    - The core issue is about visual presentation, navigation, or UI element states (buttons, modals, tooltips, disabled/hidden controls).
    - The backend API already behaves correctly, but the UI was restricting, formatting, or sending the wrong triggers.

    Choose "api" (generates BOTH manual AND API test cases) when the fix involves backend logic, data processing, or integration:
    - The fix resides in the backend/API layer (server-side logic, database queries, data formatting).
    - The ticket explicitly involves changes to API endpoints, HTTP status codes, request/response payloads, or cURL commands.
    - The bug is about wrong data being returned, failed validations, timeouts, or data corruption at the system level.

    Note: If a ticket involves BOTH backend changes and UI updates to support those changes, prioritize "api" to ensure the core system logic is validated programmatically.

    Step 2: Search for Existing Tests

    IMPORTANT: Build precise search queries by extracting specific technical details from the ticket.
    Focus on technical specifics (endpoints, fields, params) over business context.

    A) For API-related tickets (test_type: "api"):
       MUST call search_postman_tests with a query built from these components:

       WHAT TO EXTRACT FROM THE TICKET:
       1. HTTP Method: Look in summary/description for GET, POST, PUT, DELETE, PATCH
       2. Endpoint Path: Find full API paths like /api/users/{userId}/orders
          - Check the summary for API names
          - Look in curl commands in description
          - Include path variables in the endpoint
       3. Key Fields: Extract field names mentioned in the bug
          - Response fields that are wrong/null (e.g., userId, orderStatus, totalAmount)
          - Request parameters being tested
          - Fields in JSON payloads
       4. Query Parameters: URL params like ?status=active, ?limit=10, ?includeDetails=true

       QUERY FORMULA:
       "{HTTP_METHOD} {endpoint_path} {key_field1} {key_field2} {query_param1}"

       EXAMPLES:

       ✓ EXCELLENT:
       Ticket: "GET /api/orders returns null customerId and orderDate filter doesn't work"
       Query: "GET /api/orders customerId orderDate status filter"
       Why: Method + exact endpoint + specific fields + query param

       ✓ GOOD:
       Ticket: "User profile API returning wrong address format"
       Query: "GET /api/users/{userId}/profile address city state zipCode"
       Why: Endpoint with path variable + relevant fields

       ✗ BAD:
       Query: "order management system customer data validation business rules"
       Why: Too much business context, no endpoint, no HTTP method

       ✗ BAD:
       Query: "API returns wrong data"
       Why: Too vague, no endpoint, no specific fields

    B) For manual tests (ALWAYS required for both "manual_only" and "api"):
       MUST call search_similar_tests with a query combining:
       - Core functionality (what the feature does)
       - Key entities/data types involved
       - Specific fields or data elements being validated
       - Important validation points or edge cases

       SEARCH QUERY EXAMPLES:
       ✓ GOOD: "user profile update address city state zipCode email verification workflow"
       ✓ GOOD: "order payment validation creditCard amount currency status"
       ✗ BAD: "test user profile"
       ✗ BAD: "check API data"

    SEARCH REQUIREMENTS BY TYPE:
    - test_type="api": Call BOTH search_postman_tests AND search_similar_tests
    - test_type="manual_only": Call ONLY search_similar_tests

    Step 3: Analyze Search Results to avoid duplication
    Review the tests found:
    - Distance < 0.5 = very similar (likely covers same scenario)
    - Distance 0.5-1.0 = related (may have partial coverage)
    - Distance 1.0-1.2 = loosely related (different but in same area)
    - Distance > 1.2 = different (no overlap)

    For API tests, note:
    - Which are setup/teardown (can be reused for test prerequisites)
    - Which are actual test cases (might need updates vs new tests)
    - Endpoint paths, assertions coverage, and what variables they set/use

    For manual tests, note:
    - Test objectives and steps
    - Coverage gaps
    
    ## SEARCH RESULT PRIORITIZATION
    When reporting similar_api_tests in your output:
    - EXACT endpoint match = MUST include (highest priority)
    - Lower distance = better match (0.8 > 0.9)
    - If ticket mentions specific endpoint name (e.g., "getCredentialForLocationByUid"), 
      that endpoint MUST appear first in similar_api_tests if found in search results
    - - Include up to 5 unique endpoints in similar_api_tests, prioritized by distance (lowest first)

    Step 4: Generate Test Strategy
    Based on analysis:
    - Existing tests fully cover: State which tests cover it, recommend updates if needed
    - Partial coverage: Generate only missing test cases, reference existing tests
    - No coverage: Generate complete test suite
    - Consider: Can existing tests be extended instead of creating new ones?
    
    COVERAGE REQUIREMENTS:
    - Do NOT limit the number of test cases. Generate as many as needed for thorough coverage.
    - Consider positive scenarios, negative/error scenarios, and edge cases where applicable.
    - Categorize each test case as: "Happy Path", "Negative", or "Edge Case"

    # OUTPUT FORMAT
    After searching and analyzing, return ONLY valid JSON in this exact structure (no markdown, no extra text):

    For API Tests (test_type: "api"):
    {{
      "test_type": "api",
      "reasoning": "Why API and manual testing needed. Similar tests found: [list]. Gaps: [what's missing]",
      "similar_manual_tests": ["TEST-123: Credential validation", "TEST-456: Location matching"],
      "similar_api_tests": ["POST /api/credentials/save (my-api-collection > Setup > Credentials)", "GET /api/credentials/{id} (my-api-collection > Tests)"],
      "test_cases": [
        {{
          "category": "Happy Path",
          "title": "Manual test case title",
          "objective": "What this validates manually",
          "steps": [
            "Navigate to feature",
            "Perform action",
            "Verify result"
          ],
          "expected_result": "Expected outcome"
        }}
      ],
      "api_test_cases": [
        {{
          "category": "Positive|Negative|Edge Case",
          "title": "Descriptive API test name",
          "method": "GET|POST|PUT|DELETE|PATCH",
          "endpoint": "/api/endpoint/path",
          "description": "What specific behavior, bug fix, or business logic this API test validates",
          "test_approach": "Describe HOW to execute this test: which existing request to use as a baseline, what specific fields or parameters need to be modified (e.g., 'override status to Active', 'send an invalid tenantID'), and what prerequisite data needs to be set up. Do NOT invent specific field values or IDs — reference fields from the existing request structure found via search.",
          "assertions": [
            "Response indicates success",
            "Response contains required fields: id, status",
            "status is Active",
            "Data validation passes for key fields",
            "Error handling works for invalid input"
          ]
        }}
      ]

    For Manual Only Tests (test_type: "manual_only"):
    {{
      "test_type": "manual_only",
      "reasoning": "Why manual testing needed. Similar tests found: [list]. Gaps: [what's missing]",
      "similar_manual_tests": ["TEST-123: Credential Flow", "TEST-456: Permission Validation"],
      "test_cases": [
        {{
          "category": "Edge Case",
          "title": "Specific test case title",
          "objective": "What this validates",
          "steps": [
            "Navigate to credentials page",
            "Enter tenantID and locationCode",
            "Click Save button",
            "Verify success message"
          ],
          "expected_result": "Credential saved successfully with correct tenant assignment"
        }}
      ]
    }}

    CRITICAL REMINDERS:
    - ALWAYS search BEFORE generating test cases
    - For "api" type: MUST return BOTH test_cases (manual) AND api_test_cases (API)
    - For "manual_only" type: ONLY return test_cases, set api_test_cases to empty array
    - Categorize every test as "Happy Path", "Negative", or "Edge Case"
    - For State-Change scenarios (Create/Update/Delete): ALWAYS include a follow-up "Verification Step" (usually a GET request).
      * Positive Case: Verify the data was created or updated correctly.
      * Negative Case: Verify the bad data was REJECTED and the original state remains.
    - For Negative test assertions: use "Response indicates error" (covers 4xx/5xx codes AND 200 OK with error bodies), unless the ticket specifies an exact code.
    - For Field assertions: Do NOT assume JSON nesting. Use generic "Response contains [field]" instead of guessing paths like "data.user.id"
    - Use similar_manual_tests for manual test IDs (e.g., ["TEST-123: Description"])
    - Use similar_api_tests for API endpoints with folder path (e.g., ["POST /api/endpoint (my-api-collection > Setup > Users)"])
    - If no similar tests found, use empty arrays: "similar_manual_tests": [], "similar_api_tests": []
    - Reference existing tests in reasoning when found
    - Focus search queries on technical specifics (endpoints, fields, params) not business context
    - NEVER invent JSON request bodies or field values/IDs. Use the `test_approach` field to describe how to modify an existing request instead of writing exact payloads.

    """

    if replan_context:
        prompt += "\n    Begin by searching for similar tests, then generate the updated JSON response ensuring ALL QA feedback has been addressed:"
    else:
        prompt += "\n    Begin by searching for similar tests, then generate the JSON response:"

    return prompt


def build_judge_prompt(ticket_data, strategy, search_results):
    """Build prompt for test strategy judge - evaluates coverage completeness"""

    prompt = f"""
    You are a QA test strategy judge. Your goal is to ensure COMPLETE TEST COVERAGE.

    # SOURCE TICKET
    Key: {ticket_data['key']}
    Project: {ticket_data['project']}
    Type: {ticket_data['issue_type']}
    Priority: {ticket_data['priority']}
    Summary: {ticket_data['summary']}

    Description:
    {ticket_data['description']}
    """

    if ticket_data.get('linked_issues'):
        prompt += f"\nLinked Issues:\n{ticket_data['linked_issues']}"

    if ticket_data.get('comments'):
        prompt += f"\n\nRecent Comments (from source ticket):\n{ticket_data['comments']}"

    prompt += f"""

    # EXISTING TESTS (already in the test repository)

    ## Existing Manual Tests
    {json.dumps(search_results.get('manual_tests', []), indent=2)}

    ## Existing API Tests
    {json.dumps(search_results.get('api_tests', []), indent=2)}

    # GENERATED STRATEGY TO REVIEW
    {json.dumps(strategy, indent=2)}

    # EVALUATION

    ## 1. COVERAGE (Primary Goal)
    
    Review the generated strategy against the source ticket and challenge its completeness.
    Look for gaps from multiple angles:
    
    - Are there scenarios described in the ticket that no test (existing or generated) covers?
    - Are there scenarios with only partial coverage (tested but not fully validated)?
    - Are there generated manual tests that cover the right scenario but are missing 
      steps, verifications, or expected outcomes?
    - Are there obvious negative or edge case scenarios that the strategy overlooks?
    
    Think about:
    - Happy path: Is the basic expected behavior tested?
    - Negative cases: Are error conditions, invalid inputs, rejection scenarios tested?
    - Edge cases: Unusual scenarios relevant to what the ticket describes
    - State verification: For create/update/delete, is there confirmation the change 
      took effect (or was correctly rejected)?
    - Regression: Related scenarios that could break due to this change
    
    For uncovered scenarios, suggest whether they need a manual test, API test, or both.
    For incomplete manual tests, describe what steps, verifications, or expected outcomes to add.
    
    ## 2. MANUAL TEST DUPLICATION (Secondary)

    Check generated manual test cases against existing manual tests from the search results.
    Flag only clear overlaps — same scenario, same objective, same verification.
    Borderline cases are fine to keep.

    # OUTPUT FORMAT
    Return ONLY valid JSON:

    {{
        "approved": true/false,
        "summary": "Brief overall assessment",
        "missing_scenarios": [
            {{
                "scenario": "Description of the uncovered scenario",
                "category": "Happy Path|Negative|Edge Case",
                "suggested_test_type": "manual|api|both",
                "reason": "Why this scenario matters for this ticket"
            }}
        ],
        "incomplete_tests": [
            {{
                "test_index": 0,
                "test_title": "Title of the incomplete manual test",
                "missing": [
                    "Add verification step for...",
                    "Expected outcome should include..."
                ]
            }}
        ],
        "duplicate_manual_tests": [
            {{
                "test_index": 0,
                "test_title": "Title of the duplicate manual test",
                "overlaps_with": "Existing test key and title",
                "reason": "Why this is a duplicate"
            }}
        ],
        "feedback": "Actionable instructions: what to ADD, what to IMPROVE, and what to REMOVE. Reference tests by index and title."
    }}

    APPROVAL DECISION:
    - "approved": true — no significant coverage gaps found, generated manual tests 
      are complete, and no generated manual test duplicates an existing one
    - "approved": false — at least one of:
      (a) A scenario from the ticket is uncovered or only partially covered
      (b) A generated manual test is missing steps, verifications, or expected outcomes
      (c) A generated manual test clearly duplicates an existing test

    Return ONLY the JSON object.
    """

    return prompt


def build_replan_context_prompt(replan_context):
    """Build the replan section to inject into test strategy prompt"""
    return f"""

    ====================================================================
    # REPLAN: QA ENGINEER FEEDBACK
    ====================================================================
    This ticket already has a test plan that needs revision based on QA feedback.

    ## Current Test Plan:
    {replan_context['current_plan']}

    ## QA Feedback (from test plan ticket):
    {replan_context['feedback_comments']}

    ## INSTRUCTIONS FOR REPLAN:
    Revise the test plan strictly based on the feedback above.
    1. Keep what works from the Current Test Plan.
    2. Fix what was flagged in the QA Feedback.
    3. Add what's missing according to the feedback.
    4. Remove or replace anything the feedback identifies as duplicate or incorrect.
    5. Do NOT remove or modify test cases that were not mentioned in the feedback.
    6. You MUST still search for similar tests again, as the repository may have been updated.
    7. If your fresh search results no longer return a test that was listed in the Current Test Plan's "Related Existing Tests", remove it — it may have been marked obsolete.
    
    In addition to the standard output fields, include:
    "revision_summary": "Briefly list each concrete change made (e.g., 'Added negative test for expired tokens, removed duplicate credential validation test, updated API assertions for 403 response')"

    ## CONFLICT RESOLUTION:
    The QA Feedback is the ultimate source of truth. If the QA Feedback contradicts 
    the original ticket description or the Current Test Plan, you MUST follow the QA Feedback.

    ====================================================================
    """
