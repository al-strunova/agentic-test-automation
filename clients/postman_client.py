import requests
import config


class PostmanClient:
    def __init__(self):
        """Initialize Postman client with API key"""
        self.base_url = config.POSTMAN_BASE_URL
        self.api_key = config.POSTMAN_API_KEY
        self.workspace_id = config.POSTMAN_WORKSPACE_ID

        if not self.base_url:
            raise ValueError("Missing POSTMAN_BASE_URL in config")
        if not self.api_key:
            raise ValueError("Missing POSTMAN_API_KEY in config")
        if not self.workspace_id:
            raise ValueError("Missing POSTMAN_WORKSPACE_ID in config")

        self.headers = {
            "X-Api-Key": self.api_key,
            "Content-Type": "application/json"
        }

        print("[INFO] Postman client initialized")

    def _make_request(self, endpoint):
        """Make authenticated GET request to Postman API"""
        url = f"{self.base_url}{endpoint}"

        response = requests.get(url, headers=self.headers)
        response.raise_for_status()
        return response.json()

    def get_collections(self):
        """Get all collections in the workspace"""
        endpoint = f"/collections?workspace={self.workspace_id}"

        try:
            response = self._make_request(endpoint)
            collections = response.get('collections', [])
            print(f"[POSTMAN] Found {len(collections)} collections in workspace")
            return collections
        except requests.exceptions.HTTPError as e:
            print(f"[POSTMAN] Error fetching collections: {e}")
            return []
        except Exception as e:
            print(f"[POSTMAN] Unexpected error: {e}")
            return []

    def get_collection_full(self, collection_id):
        """Get full collection details including all requests"""
        endpoint = f"/collections/{collection_id}"

        try:
            response = self._make_request(endpoint)
            return response.get('collection', {})
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                print(f"[POSTMAN] Collection not found: {collection_id}")
                return None
            print(f"[POSTMAN] Error fetching collection {collection_id}: {e}")
            return None
        except Exception as e:
            print(f"[POSTMAN] Unexpected error fetching {collection_id}: {e}")
            return None

    def get_environments(self):
        """Get all environments in the workspace"""
        endpoint = f"/environments?workspace={self.workspace_id}"

        try:
            response = self._make_request(endpoint)
            environments = response.get('environments', [])
            print(f"[POSTMAN] Found {len(environments)} environments")
            return environments
        except Exception as e:
            print(f"[POSTMAN] Error fetching environments: {e}")
            return []

    def get_environment_full(self, environment_id):
        """Get full environment with all values"""
        endpoint = f"/environments/{environment_id}"

        try:
            response = self._make_request(endpoint)
            return response.get('environment', {})
        except Exception as e:
            print(f"[POSTMAN] Error fetching environment {environment_id}: {e}")
            return None
