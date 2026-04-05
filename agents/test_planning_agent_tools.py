"""
LLM function calling tool schemas for Test Planning Agent
"""

TOOL_DEFINITIONS = [
    {
        "name": "search_similar_tests",
        "description": "Search the manual test case repository (JIRA Zephyr test issues) for similar existing test cases.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query combining ticket title, description, and labels."
                },
                "project": {
                    "type": "string",
                    "description": "JIRA project key to filter results (e.g., 'CRED', 'ENG')"
                }
            },
            "required": ["query", "project"]
        }
    },
    {
        "name": "search_postman_tests",
        "description": "Search the Postman API test repository for similar existing API test cases.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query combining endpoint, method, and purpose."
                },
                "collection": {
                    "type": "string",
                    "description": "Postman collection name to filter results (optional)"
                }
            },
            "required": ["query"]
        }
    }
]