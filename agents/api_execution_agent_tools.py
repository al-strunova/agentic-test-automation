"""
LLM function calling tool schemas for API Execution Agent planning phase.

Used when LLM needs to fetch complete request bodies before building overrides.
"""

TOOL_DEFINITIONS = [
    {
        "name": "get_request_body",
        "description": "Fetch the complete request body from a Postman request by its UID. Use this BEFORE creating an override to get the full body structure with all required fields (e.g., RequestHeader). The test strategy body is incomplete - it only shows what to change.",
        "parameters": {
            "type": "object",
            "properties": {
                "postman_uid": {
                    "type": "string",
                    "description": "The Postman UID of the request to fetch the body from"
                }
            },
            "required": ["postman_uid"]
        }
    }
]