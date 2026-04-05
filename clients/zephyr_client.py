import jwt
import time
import requests
from urllib.parse import urlencode
import config


class ZephyrClient:
    def __init__(self):
        """Initialize Zephyr client with credentials"""
        self.base_url = config.ZEPHYR_BASE_URL
        self.api_key = config.ZEPHYR_API_KEY
        self.secret_key = config.ZEPHYR_SECRET_KEY
        self.account_id = config.ZEPHYR_ACCOUNT_ID

        if not all([self.api_key, self.secret_key, self.account_id]):
            raise ValueError("Missing Zephyr credentials in config")

        print("[INFO] Zephyr client initialized")

    def generate_jwt(self, method='GET', endpoint='', params=None):
        """Generate JWT token for Zephyr API authentication"""
        # JWT expires in 5 minutes
        expiry = int(time.time()) + 300

        # Build canonical request string for QSH
        method = method.upper()
        if not endpoint.startswith('/'):
            endpoint = '/' + endpoint

        query = ''
        if params:
            # Zephyr/Atlassian require sorted, URL-encoded query string
            query = urlencode(sorted(params.items()))

        # Canonical path for JWT
        canonical_path = f"{method}&{endpoint}&{query}"

        # Create payload
        payload = {
            'sub': self.account_id,
            'qsh': self._create_qsh(canonical_path),
            'iss': self.api_key,
            'iat': int(time.time()),
            'exp': expiry
        }

        # Generate token
        token = jwt.encode(payload, self.secret_key, algorithm='HS256')
        return token

    def _create_qsh(self, canonical_path):
        """Create Query String Hash for JWT"""
        import hashlib
        return hashlib.sha256(canonical_path.encode('utf-8')).hexdigest()

    def _make_request(self, method, endpoint, params=None, **kwargs):
        """Make authenticated request to Zephyr API"""
        # Generate JWT for this specific request
        token = self.generate_jwt(method=method, endpoint=endpoint, params=params)

        # Build full URL
        url = f"{self.base_url}{endpoint}"

        # Set headers
        headers = {
            'Authorization': f'JWT {token}',
            'Content-Type': 'application/json',
            "zapiAccessKey": self.api_key
        }

        # Make request
        response = requests.request(method, url, headers=headers, params=params, **kwargs)

        # Check for errors
        response.raise_for_status()

        return response.json()

    def get_test_steps(self, issue_id, projectId):
        """Fetch test steps for a test case"""
        endpoint = f'/public/rest/api/1.0/teststep/{issue_id}'

        try:
            response = self._make_request('GET', endpoint, params={'projectId': projectId})

            # Parse test steps from response
            steps = []
            if isinstance(response, list):
                for step in response:
                    # Extract step description/action
                    step_text = step.get('step', '') or step.get('description', '')
                    if step_text:
                        steps.append(step_text)

            return steps

        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 429:
                # Rate limit hit
                print(f"[ZEPHYR] Rate limit reached, skipping steps for {issue_id}")
                return []
            if e.response.status_code == 404:
                # No test steps found
                return []
            raise
        except Exception as e:
            print(f"[ZEPHYR] Error fetching steps for {issue_id}: {e}")
            return []