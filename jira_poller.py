import os
import sys
import time
import traceback
from datetime import datetime
import json

from jira import JIRA

import config
from clients import PostmanClient
from sync import PostmanSync
from sync import TestRepositorySync
from sync import VectorStore


class JIRAPoller:
    def __init__(self, worker=None, jql=None, agent_mode=None):
        """Initialize JIRA poller with worker and JQL query"""
        os.makedirs('data', exist_ok=True)

        print(f"\n{'=' * 70}")
        print("QA AUTOMATION AGENT - STARTUP")
        print(f"{'=' * 70}")
        print(f"-> Connecting to JIRA: {config.JIRA_SERVER}")

        try:
            self.jira = JIRA(
                server=config.JIRA_SERVER,
                basic_auth=(config.JIRA_EMAIL, config.JIRA_TOKEN)
            )
            print(" JIRA connected")
        except Exception as e:
            print(f" JIRA connection failed: {e}")
            raise

        # Store worker and JQL
        self.worker = worker
        self.jql = jql
        self.agent_mode = agent_mode

        # Initialize vector stores
        if self.agent_mode == "plan":
            print(f" Loading test repository...")
            self.manual_test_vector_store = VectorStore(collection_name=config.MANUAL_TEST_COLLECTION)
            self.manual_test_sync = TestRepositorySync(self.jira)
            self.last_manual_test_sync = None

        print(f" Loading Postman test repository...")
        self.postman_vector_store = VectorStore(collection_name=config.API_TEST_COLLECTION)
        self.postman_client = PostmanClient()
        self.postman_sync = PostmanSync(self.postman_client)
        self.last_postman_sync = None

        # worker initializes its own LLM client
        if self.worker:
            print(f" Initializing worker: {self.worker.__class__.__name__}")

        print(f" All systems ready")
        print(f"{'=' * 70}\n")

    def poll(self):
        """Query JIRA and process tickets"""
        jql = self.jql
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Running query...")
        print(f"  JQL: {jql}...")

        try:

            issues = self.jira.search_issues(
                jql,
                maxResults=config.MAX_RESULTS,
                expand='comment'
            )

            print(f"  Found {len(issues)} tickets")

            if not self.worker:
                print("  WARNING: No worker configured, skipping processing")
                return

            processed = 0
            skipped = 0

            for issue in issues:
                labels = issue.fields.labels or []

                # Skip based on mode
                if self.agent_mode == "plan" and config.PROCESSED_LABEL in labels:
                    print(f"  {issue.key} - already processed, skipping")
                    skipped += 1
                    continue
                elif self.agent_mode == "api" and config.API_EXECUTED_LABEL in labels:
                    print(f"  {issue.key} - already executed, skipping")
                    skipped += 1
                    continue

                print(f"\n{'=' * 70}\n")
                print(f"  {issue.key} - processing...")
                result = self.worker.process_ticket(issue)

                # Stop on rate limit
                if isinstance(result, dict) and result.get("reason") == "rate_limit":
                    print(f"  Rate limit hit - stopping poll run")
                    break

                processed += 1

                # Re-sync after every N tickets (for backlog processing)
                if self.agent_mode == "plan" and processed % config.RESYNC_EVERY_N_TICKETS == 0:
                    print(f"  Re-syncing test repository after {processed} tickets...")
                    self.sync_manual_test_repository_incremental()

            print(f"  Done: {processed} processed, {skipped} skipped")

        except Exception as e:
            print(f"[ERROR] Poll failed: {e}")
            traceback.print_exc()
            sys.exit(1)

    def sync_manual_test_repository(self):
        """Sync manual test cases from JIRA to vector database"""
        try:
            print(f"\n{'-' * 70}")
            print("Syncing Test Repository")
            print(f"{'-' * 70}")

            test_cases = self.manual_test_sync.fetch_all_test_cases()
            self.manual_test_vector_store.store_test_cases(test_cases)
            self.last_manual_test_sync = datetime.now()
            self._save_last_manual_sync()

            print(f" Synced {len(test_cases)} test cases")
            print(f"{'-' * 70}\n")
        except Exception as e:
            print(f" Manual test repository sync failed: {e}")
            traceback.print_exc()

    def sync_postman_test_repository(self):
        """Sync Postman API test cases to vector database"""
        try:
            print(f"\n{'-' * 70}")
            print("Syncing Postman Test Repository")
            print(f"{'-' * 70}")

            # Check if recent sync exists
            cache_file = config.POSTMAN_COLLECTION_CACHE_FILE
            if os.path.exists(cache_file):
                with open(cache_file, 'r') as f:
                    cache = json.load(f)
                last_fetched = datetime.fromisoformat(cache.get('last_fetched', ''))
                age_hours = (datetime.now() - last_fetched).total_seconds() / 3600

                if age_hours < config.POSTMAN_COLLECTION_REFRESH_HOURS:
                    print(f"  Postman sync skipped (last sync: {age_hours:.1f}h ago)")
                    return

            api_tests = self.postman_sync.fetch_all_requests(
                projects=config.PROJECTS,
                force_refresh=False
            )

            self.postman_vector_store.store_api_tests(api_tests)

            print(f" Synced {len(api_tests)} API tests")
            print(f"{'-' * 70}\n")
        except Exception as e:
            print(f" Postman test repository sync failed: {e}")
            traceback.print_exc()

    def run(self, run_mode="poll", force_full_sync=False):
        """Run the agent"""
        print(f"{'=' * 70}")
        print(f"QA AGENT - MODE: {self.agent_mode.upper()} / {run_mode.upper()}")
        print(f"{'=' * 70}")
        print(f"Max results: {config.MAX_RESULTS}")

        if run_mode == "poll":
            print(f"Poll interval: {config.POLL_INTERVAL}s")

        print(f"{'=' * 70}\n")

        # Sync repositories on startup
        if self.agent_mode == "plan":
            if force_full_sync:
                print("Force full sync requested...")
                self.sync_manual_test_repository()
            elif self.manual_test_vector_store.is_empty():
                print("Vector DB empty - running full sync...")
                self.sync_manual_test_repository()
            else:
                saved = self._load_last_manual_sync()
                if saved:
                    print(f"Vector DB exists - incremental sync since {saved.strftime('%Y-%m-%d %H:%M')}...")
                    self.last_manual_test_sync = saved
                else:
                    print("Vector DB exists - no sync state, syncing last 24h...")
                    from datetime import timedelta
                    self.last_manual_test_sync = datetime.now() - timedelta(hours=config.TEST_SYNC_INTERVAL_HOURS)
                self.sync_manual_test_repository_incremental()
            self.last_manual_test_sync = datetime.now()
            self._save_last_manual_sync()
            self.sync_postman_test_repository()
            self.last_postman_sync = datetime.now()
        elif self.agent_mode == "api":
            self.sync_postman_test_repository()
            self.last_postman_sync = datetime.now()

        print(f"{'-' * 70}")
        print("Running single pass..." if run_mode == "once" else "Monitoring for events...")
        print(f"{'-' * 70}\n")

        while True:
            try:
                self.poll()
                if self.agent_mode == "plan":
                    self.poll_replans()
            except KeyboardInterrupt:
                print("\nShutting down...")
                break
            except Exception as e:
                print(f"[ERROR] {e}")
                traceback.print_exc()
                sys.exit(1)

            if run_mode == "once":
                print("Completed.")
                break

            # Check if repos need refresh
            if self.agent_mode == "plan":
                if (datetime.now() - self.last_manual_test_sync).total_seconds() >= config.TEST_SYNC_INTERVAL_HOURS * 3600:
                    self.sync_manual_test_repository_incremental()
                    self.last_manual_test_sync = datetime.now()

            if self.last_postman_sync and (datetime.now() - self.last_postman_sync).total_seconds() >= config.POSTMAN_COLLECTION_REFRESH_HOURS * 3600:
                self.sync_postman_test_repository()
                self.last_postman_sync = datetime.now()

            time.sleep(config.POLL_INTERVAL)

    def sync_manual_test_repository_incremental(self):
        """Incremental sync - only tests updated since last sync"""
        try:
            print(f"\n{'-' * 70}")
            print("Incremental Test Repository Sync")
            print(f"{'-' * 70}")

            test_cases, obsolete_keys = self.manual_test_sync.fetch_test_cases_since(self.last_manual_test_sync)

            if obsolete_keys:
                self.manual_test_vector_store.delete_test_cases(obsolete_keys)

            if test_cases:
                self.manual_test_vector_store.store_test_cases(test_cases)
                print(f"  Synced {len(test_cases)} updated test cases")
            else:
                print(f"  No new/updated test cases")

            self.last_manual_test_sync = datetime.now()
            self._save_last_manual_sync()
            print(f"{'-' * 70}\n")

        except Exception as e:
            print(f"  Incremental sync failed: {e}")

    def _load_last_manual_sync(self):
        """Load last manual test sync time from disk"""
        try:
            if os.path.exists(config.MANUAL_TEST_SYNC_STATE_FILE):
                with open(config.MANUAL_TEST_SYNC_STATE_FILE, 'r') as f:
                    data = json.load(f)
                return datetime.fromisoformat(data['last_sync'])
        except Exception as e:
            print(f"  Could not load sync state: {e}")
        return None

    def _save_last_manual_sync(self):
        """Save last manual test sync time to disk"""
        try:
            with open(config.MANUAL_TEST_SYNC_STATE_FILE, 'w') as f:
                json.dump({'last_sync': self.last_manual_test_sync.isoformat()}, f)
        except Exception as e:
            print(f"  Could not save sync state: {e}")

    def poll_replans(self):
        """Check for TEST tickets that need replanning"""
        jql = config.build_jql("replan")
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Checking for replans...")

        try:
            issues = self.jira.search_issues(jql, maxResults=config.MAX_RESULTS, expand='comment')
            print(f"  Found {len(issues)} replan requests")

            for issue in issues:
                print(f"  {issue.key} - replanning...")
                self.worker.process_replan(issue)

        except Exception as e:
            print(f"[ERROR] Replan poll failed: {e}")
            traceback.print_exc()
