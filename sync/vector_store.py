import os

import chromadb
from chromadb.config import Settings
import config
from datetime import datetime


class VectorStore:
    def __init__(self, collection_name=None):
        """Initialize ChromaDB client"""
        if collection_name is None:
            collection_name = config.MANUAL_TEST_COLLECTION

        self.collection_name = collection_name

        # Create directory if it doesn't exist
        os.makedirs(config.VECTOR_DB_PATH, exist_ok=True)

        # Create persistent client
        self.client = chromadb.PersistentClient(
            path=config.VECTOR_DB_PATH,
            settings=Settings(anonymized_telemetry=False)
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": f"Test repository: {collection_name}"}
        )

    def store_test_cases(self, test_cases, batch_size=5000):
        """Store test cases in vector database"""
        if not test_cases:
            print("No test cases to store")
            return

        # Prepare data for ChromaDB
        ids = []
        documents = []
        metadatas = []

        for tc in test_cases:
            ids.append(tc['key'])

            doc_parts = [tc['title'], tc['description']]
            if tc['labels']:
                doc_parts.append(f"Labels: {' '.join(tc['labels'])}")
            if tc.get('comments'):
                doc_parts.append(f"Comments: {tc['comments']}")
            doc_text = '\n\n'.join(filter(None, doc_parts))
            documents.append(doc_text)

            metadatas.append({
                'title': tc['title'],
                'project': tc['project'],
                'project_id': tc['project_id'],
                'issue_id': tc['id'],
                'components': ','.join(tc['components']) if tc['components'] else '',
                'labels': ','.join(tc['labels']) if tc['labels'] else '',
                'created': tc['created'],
                'updated': tc['updated'],
                'comments': tc.get('comments', ''),
            })

        # Batch upsert to ChromaDB
        total = len(ids)
        for i in range(0, total, batch_size):
            end = min(i + batch_size, total)
            self.collection.upsert(
                ids=ids[i:end],
                documents=documents[i:end],
                metadatas=metadatas[i:end]
            )
            print(f"  Stored batch {i // batch_size + 1}: {end}/{total}")

    def store_api_tests(self, api_tests, batch_size=5000):
        """Store API tests (from Postman) in vector database"""
        if not api_tests:
            print("No API tests to store")
            return

        ids = []
        documents = []
        metadatas = []

        for test in api_tests:
            ids.append(test['id'])
            documents.append(test['document'])

            # Sanitize metadata - convert lists to strings
            clean_metadata = {}
            for key, value in test['metadata'].items():
                if isinstance(value, list):
                    clean_metadata[key] = ', '.join(str(v) for v in value)
                else:
                    clean_metadata[key] = value
            metadatas.append(clean_metadata)

        # Batch upsert
        total = len(ids)
        for i in range(0, total, batch_size):
            end = min(i + batch_size, total)
            self.collection.upsert(
                ids=ids[i:end],
                documents=documents[i:end],
                metadatas=metadatas[i:end]
            )
            print(f"  Stored batch {i // batch_size + 1}: {end}/{total}")

    def search_similar_tests(self, query_text, project=None, top_k=config.VECTOR_SEARCH_TOP_K):
        """
        Search for similar test cases (works for both manual and API tests)

        Args:
            query_text: Text to search (ticket summary + description)
            project: Optional project filter (for manual tests only - not used for API tests)
            top_k: Number of results (defaults to config)

        Returns:
            List of similar test cases with similarity scores
            Each result has a 'type' field ('manual' or 'api') based on collection name
        """

        # Build where filter if project specified (only works for manual tests)
        where_filter = None
        if project and self.collection_name == config.MANUAL_TEST_COLLECTION:
            where_filter = {"project": project}
        if project and self.collection_name == config.API_TEST_COLLECTION:
            collections = list(config.PROJECT_POSTMAN_CONFIG.get(project, {}).keys())
            if not collections:
                print(f"[WARNING] No Postman collections mapped for project {project}")
                return []
            where_filter = {"collection_name": {"$in": collections}}

        # Query ChromaDB
        results = self.collection.query(
            query_texts=[query_text],
            n_results=top_k,
            where=where_filter
        )

        # Format results and filter by threshold
        similar_tests = []
        if results['ids'] and results['ids'][0]:
            for i in range(len(results['ids'][0])):
                distance = results['distances'][0][i] if results['distances'] else None

                # Filter by similarity threshold
                if distance and distance > config.VECTOR_SEARCH_SIMILARITY_THRESHOLD:
                    continue

                metadata = results['metadatas'][0][i]

                # Determine test type based on collection name
                if self.collection_name == config.MANUAL_TEST_COLLECTION:
                    # Manual test (JIRA/Zephyr)
                    similar_tests.append({
                        'type': 'manual',
                        'key': results['ids'][0][i],
                        'issue_id': metadata['issue_id'],
                        'title': metadata['title'],
                        'project': metadata['project'],
                        'project_id': metadata['project_id'],
                        'components': metadata['components'].split(',') if metadata.get('components') else [],
                        'labels': metadata['labels'].split(',') if metadata.get('labels') else [],
                        'distance': distance,
                        'document': results['documents'][0][i]
                    })
                elif self.collection_name == config.API_TEST_COLLECTION:
                    # API test (Postman) - return ALL metadata fields
                    similar_tests.append({
                        'type': 'api',
                        'key': results['ids'][0][i],
                        'name': metadata.get('name', 'Unnamed'),
                        'collection_name': metadata.get('collection_name', ''),
                        'folder_path': metadata.get('folder_path', ''),
                        'method': metadata.get('method', ''),
                        'endpoint': metadata.get('endpoint', ''),
                        'query_params': metadata.get('query_params', ''),
                        'body_params': metadata.get('body_params', ''),
                        'has_request_body': metadata.get('has_request_body', False),
                        'has_test_scripts': metadata.get('has_test_scripts', False),
                        'test_count': metadata.get('test_count', 0),
                        'test_script': metadata.get('test_script', ''),  # Full test script for LLM!
                        'is_setup': metadata.get('is_setup', False),
                        'is_teardown': metadata.get('is_teardown', False),
                        'postman_uid': metadata.get('postman_uid', ''),
                        'distance': distance,
                        'document': results['documents'][0][i],
                        'variables_used': metadata.get('variables_used', ''),
                        'variables_set': metadata.get('variables_set', '')
                    })

        return similar_tests

    def is_empty(self):
        """Check if collection has any documents"""
        return self.collection.count() == 0

    def delete_test_cases(self, keys):
        """Remove test cases from vector database by key"""
        if not keys:
            return
        self.collection.delete(ids=keys)
        print(f"  Deleted {len(keys)} obsolete test cases from {self.collection_name}")
