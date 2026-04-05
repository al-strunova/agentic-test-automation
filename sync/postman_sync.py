import re
import json
import os
from datetime import datetime, timedelta
import config


class PostmanSync:
    def __init__(self, postman_client):
        """Initialize Postman sync with client"""
        self.client = postman_client

    def _load_collection_cache(self):
        """Load cached collection list from disk"""
        cache_file = config.POSTMAN_COLLECTION_CACHE_FILE

        if not os.path.exists(cache_file):
            return None

        try:
            with open(cache_file, 'r') as f:
                cache_data = json.load(f)

            # Check if cache is fresh
            last_fetched = datetime.fromisoformat(cache_data.get('last_fetched', ''))
            cache_age = datetime.now() - last_fetched
            max_age = timedelta(hours=config.POSTMAN_COLLECTION_REFRESH_HOURS)

            if cache_age < max_age:
                print(f"[POSTMAN SYNC] Using cached collections (age: {cache_age.days} days)")
                return cache_data.get('collections', [])
            else:
                print(f"[POSTMAN SYNC] Cache expired (age: {cache_age.days} days)")
                return None

        except (json.JSONDecodeError, ValueError, KeyError) as e:
            print(f"[POSTMAN SYNC] Cache corrupted: {e}")
            return None

    def _save_collection_cache(self, collections):
        """Save collection list to cache file"""
        cache_file = config.POSTMAN_COLLECTION_CACHE_FILE

        # Ensure data directory exists
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)

        cache_data = {
            'last_fetched': datetime.now().isoformat(),
            'collections': collections
        }

        with open(cache_file, 'w') as f:
            json.dump(cache_data, f, indent=2)

        print(f"[POSTMAN SYNC] Cached {len(collections)} collections")

    def fetch_all_requests(self, projects=None, force_refresh=False):
        """
        Fetch all API test requests from Postman workspace
        Filters collections by project names (like manual test sync)

        Args:
            projects: List of project names to filter (defaults to config.PROJECTS)
            force_refresh: Force refresh collection list from API (skip cache)

        Returns:
            List of formatted request dictionaries ready for vector DB
        """
        if projects is None:
            projects = config.PROJECTS

        print(f"[POSTMAN SYNC] Fetching collections for projects: {projects}")

        # Get target collection names from config
        target_collections = []
        for project in projects:
            target_collections.extend(config.PROJECT_POSTMAN_CONFIG.get(project, {}).keys())

        if not target_collections:
            print(f"[WARNING] No Postman collections mapped for projects: {projects}")
            return []

        # Try to load from cache first
        collections = None
        if not force_refresh:
            collections = self._load_collection_cache()

        # If cache miss or force refresh, fetch from API
        if collections is None:
            print(f"[POSTMAN SYNC] Fetching fresh collection list from API")
            collections = self.client.get_collections()

            if collections:
                self._save_collection_cache(collections)

        if not collections:
            print("[POSTMAN SYNC] No collections found")
            return []

        # Filter by collection names from config
        filtered_collections = [c for c in collections if c.get('name') in target_collections]

        print(f"[POSTMAN SYNC] Found {len(filtered_collections)} collections matching projects")

        # Extract requests from each collection
        all_requests = []
        for collection_summary in filtered_collections:
            collection_uid = collection_summary['uid']
            collection_name = collection_summary['name']

            print(f"[POSTMAN SYNC] Processing: {collection_name}")

            # Get full collection details
            full_collection = self.client.get_collection_full(collection_uid)
            if not full_collection:
                continue

            # Extract collection variables
            collection_variables = self._extract_collection_variables(full_collection)

            # Recursively extract requests
            items = full_collection.get('item', [])
            requests = self._extract_requests_recursive(
                items=items,
                collection_name=collection_name,
                collection_variables=collection_variables,
                folder_path=""
            )

            self._save_collection_files(collection_name, requests, collection_variables, full_collection)

            all_requests.extend(requests)
            print(f"[POSTMAN SYNC]   Extracted {len(requests)} requests")

        print(f"[POSTMAN SYNC] Total requests extracted: {len(all_requests)}")
        return all_requests

    def _extract_collection_variables(self, collection):
        """Extract collection variables into a dict for easy lookup"""
        variables = {}

        if 'variable' in collection:
            for var in collection['variable']:
                key = var.get('key')
                value = var.get('value')
                if key and value:
                    variables[key] = value

        return variables

    def _extract_requests_recursive(self, items, collection_name, collection_variables, folder_path=""):
        """
        Recursively walk through folders and extract requests

        Args:
            items: List of items (can be folders or requests)
            collection_name: Name of the collection
            collection_variables: Dict of collection variables
            folder_path: Current folder path (e.g., "tests/Setup/Locations")

        Returns:
            List of formatted request dicts
        """
        requests = []

        for item in items:
            # Check if it's a folder (has 'item' field)
            if 'item' in item:
                # It's a folder - recurse into it
                folder_name = item.get('name', 'Unnamed')
                new_path = f"{folder_path}/{folder_name}" if folder_path else folder_name

                # Recursively process items in this folder
                sub_requests = self._extract_requests_recursive(
                    items=item['item'],
                    collection_name=collection_name,
                    collection_variables=collection_variables,
                    folder_path=new_path
                )
                requests.extend(sub_requests)

            # Check if it's a request (has 'request' field)
            elif 'request' in item:
                # It's a request - format it
                formatted = self._format_request(
                    item=item,
                    collection_name=collection_name,
                    collection_variables=collection_variables,
                    folder_path=folder_path
                )
                if formatted:
                    requests.append(formatted)

        return requests

    def _format_request(self, item, collection_name, collection_variables, folder_path):
        """
        Format a single request into document + metadata for vector DB

        Args:
            item: Request item from Postman
            collection_name: Name of collection
            collection_variables: Dict of variables
            folder_path: Folder path

        Returns:
            Dict with 'document', 'metadata', 'id'
        """
        request = item.get('request', {})
        name = item.get('name', 'Unnamed Request')
        uid = item.get('uid', '')

        # Extract basic info
        method = request.get('method', 'GET')

        # Parse URL (returns endpoint and query params only)
        endpoint, query_params = self._resolve_url(request.get('url'), collection_variables)

        # Extract test assertions (names for document, complete script for metadata)
        test_names, complete_script = self._extract_test_assertions(item.get('event', []))

        # Extract pre-request script
        prerequest_script = ''
        for event in item.get('event', []):
            if event.get('listen') == 'prerequest':
                script = event.get('script', {})
                prerequest_script = '\n'.join(script.get('exec', []))

        # Extract request body parameter names
        body_params = self._extract_body_parameters(request.get('body'))

        # Extract ALL {{variables}} used in this request (URL + body)
        url_obj = request.get('url', {})
        raw_url = url_obj.get('raw', '') if isinstance(url_obj, dict) else (url_obj or '')

        body_obj = request.get('body', {})
        raw_body = ''
        if body_obj:
            mode = body_obj.get('mode')
            if mode == 'raw':
                raw_body = body_obj.get('raw', '')
            elif mode == 'urlencoded':
                raw_body = ' '.join(p.get('value', '') for p in body_obj.get('urlencoded', []))
            elif mode == 'formdata':
                raw_body = ' '.join(p.get('value', '') for p in body_obj.get('formdata', []))

        raw_headers = ' '.join(h.get('value', '') for h in request.get('header', []) if isinstance(h, dict))
        combined_text = raw_url + ' ' + raw_body + ' ' + raw_headers
        variables_used = list(set(re.findall(r'\{\{([^}]+)\}\}', combined_text)))

        # Check if setup/teardown
        is_setup, is_teardown = self._is_setup_or_teardown(folder_path)

        # Build document text (for semantic search)
        document_parts = [
            f"Request: {name}",
            f"Method: {method}",
        ]

        # Add endpoint
        if endpoint:
            document_parts.append(f"Endpoint: {endpoint}")

        if query_params:
            document_parts.append(f"Query Parameters: {', '.join(query_params)}")

        document_parts.append(f"Collection: {collection_name}")

        if folder_path:
            document_parts.append(f"Folder: {folder_path}")

        if body_params:
            document_parts.append(f"\nBody Parameters: {', '.join(body_params)}")

        if test_names:
            document_parts.append(f"\nTest Assertions:")
            for test_name in test_names:
                document_parts.append(f"- {test_name}")

        if variables_used:
            document_parts.append(f"\nVariables Used: {', '.join(variables_used)}")

        document = "\n".join(document_parts)

        # Build metadata
        metadata = {
            'collection_name': collection_name,
            'folder_path': folder_path,
            'method': method,
            'endpoint': endpoint or '',
            'query_params': ', '.join(query_params) if query_params else '',  # Convert list to string
            'body_params': ', '.join(body_params) if body_params else '',  # Convert list to string
            'has_request_body': len(body_params) > 0,
            'has_test_scripts': len(test_names) > 0,
            'test_count': len(test_names),
            'test_names': test_names,
            'test_script': complete_script,
            'prerequest_script': prerequest_script,
            'is_setup': is_setup,
            'is_teardown': is_teardown,
            'postman_uid': uid,
            'name': name,
            'variables_used': variables_used,
            'variables_set': self._extract_variables_set(complete_script + '\n' + prerequest_script)
        }

        return {
            'id': uid,  # Use Postman UID as unique ID
            'document': document,
            'metadata': metadata
        }

    def _resolve_url(self, url_obj, variables):
        """
        Extract endpoint and query parameters from URL

        Args:
            url_obj: URL object from Postman (can be string or dict)
            variables: Dict of collection variables

        Returns:
            Tuple of (endpoint_path, query_params)
            - endpoint_path: e.g., '/users/{{userId}}/posts/{{postId}}'
            - query_params: List of query param names e.g., ['status', 'limit']
        """
        if not url_obj:
            return None, []

        # Get raw URL (string or from object)
        if isinstance(url_obj, str):
            raw_url = url_obj
        else:
            raw_url = url_obj.get('raw', '')

        if not raw_url:
            return None, []

        # Split at first ? to separate path from query
        if '?' in raw_url:
            url_parts = raw_url.split('?', 1)
            url_with_path = url_parts[0]
            query_string = url_parts[1]
        else:
            url_with_path = raw_url
            query_string = ''

        # Replace collection variables in path (like {{base_url}}, {{location}})
        resolved_path = url_with_path
        for key, value in variables.items():
            resolved_path = resolved_path.replace(f"{{{{{key}}}}}", value)

        # Extract path from URL (everything after host:port)
        # Path params like {{userId}} stay visible in the endpoint
        match = re.search(r'(?:https?://[^/]+)?(/.*?)$', resolved_path)
        endpoint = match.group(1) if match else resolved_path

        # Extract query parameter names
        query_params = []
        if query_string:
            # Split by & and extract just the param names (before =)
            for param in query_string.split('&'):
                if '=' in param:
                    param_name = param.split('=')[0]
                    query_params.append(param_name)
                else:
                    query_params.append(param)

        # Also check structured query in URL object
        if isinstance(url_obj, dict) and 'query' in url_obj:
            for query_item in url_obj.get('query', []):
                if isinstance(query_item, dict):
                    key = query_item.get('key')
                    if key and key not in query_params:
                        query_params.append(key)

        return endpoint, query_params

    def _extract_test_assertions(self, events):
        """
        Parse test scripts to extract test names and complete script

        Args:
            events: List of event objects (containing test scripts)

        Returns:
            Tuple of (test_names, complete_script)
            - test_names: List of test names (for document/search)
            - complete_script: Complete test script (for metadata/LLM reference)
        """
        test_names = []
        all_script_lines = []

        for event in events:
            if event.get('listen') != 'test':
                continue

            script = event.get('script', {})
            exec_lines = script.get('exec', [])

            # Extract test names for document
            for line in exec_lines:
                test_match = re.search(r'pm\.test\(["\'](.+?)["\']', line)
                if test_match:
                    test_names.append(test_match.group(1))

            # Store complete script for metadata
            all_script_lines.extend(exec_lines)

        # Join complete script
        complete_script = '\n'.join(all_script_lines) if all_script_lines else ''

        return test_names, complete_script

    def _extract_body_parameters(self, body):
        """Extract parameter names from request body. Returns:List of parameter names"""
        if not body:
            return []

        mode = body.get('mode')

        if not mode:
            return []

        if mode == 'raw':
            raw = body.get('raw', '')
            if not raw:
                return []

            try:
                # Replace all Postman variables with null to make valid JSON
                # We only care about keys, not values
                clean_json = re.sub(r'\{\{[^}]+\}\}', 'null', raw)
                json_obj = json.loads(clean_json)
                return self._get_json_keys(json_obj)
            except:
                # Not JSON or parse error
                return []

        elif mode == 'urlencoded':
            urlencoded = body.get('urlencoded', [])
            return [item.get('key') for item in urlencoded if item.get('key')]

        elif mode == 'formdata':
            formdata = body.get('formdata', [])
            return [item.get('key') for item in formdata if item.get('key')]

        else:
            print(f"[WARNING] Body mode '{mode}' not implemented")
            return []

    def _get_json_keys(self, obj, prefix=''):
        """Recursively extract all keys from nested JSON object"""
        keys = []

        if isinstance(obj, dict):
            for key, value in obj.items():
                full_key = f"{prefix}.{key}" if prefix else key
                keys.append(full_key)
                # Recursively get nested keys
                if isinstance(value, dict):
                    keys.extend(self._get_json_keys(value, full_key))
                elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], dict):
                    # Handle arrays of objects (use first item as template)
                    keys.extend(self._get_json_keys(value[0], full_key))

        return keys

    def _is_setup_or_teardown(self, folder_path):
        """Check if folder path indicates setup or teardown"""
        if not folder_path:
            return False, False

        lower_path = folder_path.lower()

        setup_keywords = ['setup', 'set up', 'before', 'prerequisite']
        teardown_keywords = ['teardown', 'tear down', 'after', 'cleanup', 'clean up']

        is_setup = any(keyword in lower_path for keyword in setup_keywords)
        is_teardown = any(keyword in lower_path for keyword in teardown_keywords)

        return is_setup, is_teardown

    def _save_collection_files(self, collection_name, requests, collection_variables, full_collection):
        """Save requests.json and environment.json for a collection"""
        output_dir = f"{config.POSTMAN_COLLECTION_OUTPUT_DIR}/{collection_name}"
        os.makedirs(output_dir, exist_ok=True)

        # Save requests.json (flat list)
        requests_data = {
            'name': collection_name,
            'variables': collection_variables,
            'requests': [r['metadata'] for r in requests]
        }

        with open(f"{output_dir}/requests.json", 'w') as f:
            json.dump(requests_data, f, indent=2)
        print(f"[POSTMAN SYNC] Saved {output_dir}/requests.json")

        # Save collection.json (full for execution)
        with open(f"{output_dir}/collection.json", 'w') as f:
            json.dump(full_collection, f, indent=2)
        print(f"[POSTMAN SYNC] Saved {output_dir}/collection.json")

        env_name = None
        for project_config in config.PROJECT_POSTMAN_CONFIG.values():
            if collection_name in project_config:
                env_name = project_config[collection_name]
                break

        if not env_name:
            print(f"[POSTMAN SYNC] No environment mapped for {collection_name}")
            return

        # Find and save environment
        environments = self.client.get_environments()
        for env in environments:
            if env.get('name') == env_name:
                full_env = self.client.get_environment_full(env['uid'])
                if full_env:
                    with open(f"{output_dir}/environment.json", 'w') as f:
                        json.dump(full_env, f, indent=2)
                    print(f"[POSTMAN SYNC] Saved {output_dir}/environment.json")
                return

        print(f"[POSTMAN SYNC] Environment '{env_name}' not found")

    def _extract_variables_set(self, test_script):
        """Extract variables SET by this request's test_script"""
        if not test_script:
            return []

        # Capture ALL variable-setting patterns
        patterns = [
            r'pm\.environment\.set\(["\']([^"\']+)["\']',
            r'pm\.collectionVariables\.set\(["\']([^"\']+)["\']',
            r'pm\.globals\.set\(["\']([^"\']+)["\']',
            r'pm\.variables\.set\(["\']([^"\']+)["\']',
        ]

        all_matches = []
        for pattern in patterns:
            matches = re.findall(pattern, test_script)
            all_matches.extend(matches)

        return list(set(all_matches))

