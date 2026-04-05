import json
from typing import Dict, Any, Optional
from .prompts import build_test_strategy_prompt, build_judge_prompt
from .test_planning_agent_tools import TOOL_DEFINITIONS
import config

from clients import create_provider, LLMRateLimitError
from utils import TokenTracker


class TestPlanningAgent:
    def __init__(self):
        """Initialize LLM provider"""
        self.provider = create_provider()

        # Initialize vector store for searching tests
        from sync import VectorStore
        self.vector_store = VectorStore(collection_name=config.MANUAL_TEST_COLLECTION)
        self.postman_vector_store = VectorStore(collection_name=config.API_TEST_COLLECTION)
        self.token_tracker = TokenTracker()

        # Save previously retrieved test cases
        self._last_search_results = {'manual_tests': [], 'api_tests': []}

    def generate_test_strategy(self,
                               ticket_data: Dict[str, Any],
                               replan_context: Dict[str, Any] = None,
                               exclude_keys: list = None
                               ) -> Dict[str, Any]:
        """Generate test cases using function calling"""
        prompt = build_test_strategy_prompt(ticket_data, replan_context=replan_context)

        try:
            print(f"\n{'─' * 70}")
            print(f"LLM Analysis: {ticket_data['key']}")
            print(f"{'─' * 70}")

            self._last_search_results = {'manual_tests': [], 'api_tests': []}
            self._exclude_keys = exclude_keys or []
            self.token_tracker = TokenTracker()

            response = self.provider.generate_with_tools(
                prompt=prompt,
                tool_definitions=TOOL_DEFINITIONS,
                tool_handler=self._execute_function,
                max_iterations=config.PLAN_MAX_TOOL_CALLS
            )
            self.token_tracker.track(response, "planning")

            if response.text:
                result = self._parse_response(response.text)

                # Log original strategy summary
                manual_count = len(result.get('test_cases', []))
                api_count = len(result.get('api_test_cases', []))
                print(f"  Original strategy: {manual_count} manual + {api_count} API test cases")
                for i, tc in enumerate(result.get('test_cases', [])):
                    print(f"    Manual {i + 1}: {tc.get('title', 'Untitled')}")
                for i, tc in enumerate(result.get('api_test_cases', [])):
                    print(f"    API {i + 1}: {tc.get('title', tc.get('name', 'Untitled'))}")

                # Judge validation
                verdict = self._judge_strategy(ticket_data, result)
                if verdict and not verdict.get('approved'):
                    print(f"  Judge rejected: {verdict.get('summary', 'No summary')}")
                    revised = self._revise_strategy(result, verdict)
                    if revised:
                        revised['similar_manual_tests'] = result.get('similar_manual_tests', [])
                        revised['similar_api_tests'] = result.get('similar_api_tests', [])
                        revised['test_type'] = result.get('test_type', 'manual_only')
                        result = revised
                    else:
                        print(f"  Revision failed, keeping original strategy")
                elif verdict and verdict.get('approved'):
                    print(f"  Judge approved")
                else:
                    print(f"  Judge call failed, skipping validation")

                manual_count = len(result.get('test_cases', []))
                api_count = len(result.get('api_test_cases', []))
                print(f" Generated {manual_count} manual + {api_count} API test cases")
                tokens = self.token_tracker.summary()
                print(f" Tokens: {tokens['total_tokens']:,} ({tokens['llm_calls']} calls)")
                print(f"{'─' * 70}\n")
                return result

            return self._fallback_response()

        except LLMRateLimitError:
            print(f"  Rate limit hit, skipping")
            return {"skipped": True, "reason": "rate_limit"}
        except Exception as e:
            print(f" LLM failed: {e}")
            print(f"{'─' * 70}\n")
            import traceback
            traceback.print_exc()
            return self._fallback_response()

    def _execute_function(self, function_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a tool call from the LLM"""
        if function_name == "search_similar_tests":
            result = self._search_similar_tests(arguments)
        elif function_name == "search_postman_tests":
            result = self._search_postman_tests(arguments)
        else:
            return {"error": f"Unknown function: {function_name}"}

        if isinstance(result, dict) and 'found' in result:
            if result['found'] == 0:
                print(f" Result: No similar tests found")
            else:
                print(f" Result: Found {result['found']} similar tests")

        return result

    def _search_similar_tests(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Search for similar tests and fetch their steps"""
        if not self.vector_store:
            return {"error": "Vector store unavailable"}

        query = arguments.get("query", "")
        project = arguments.get("project")

        similar_tests = self.vector_store.search_similar_tests(
            query_text=query,
            project=project,
            top_k=config.VECTOR_SEARCH_TOP_K
        )

        if self._exclude_keys:
            similar_tests = [t for t in similar_tests if t['key'] not in self._exclude_keys]

        if not similar_tests:
            return {
                "found": 0,
                "message": "No similar test cases found",
                "tests": []
            }

        # Initialize Zephyr client for fetching steps
        zephyr = None
        try:
            from clients import ZephyrClient
            zephyr = ZephyrClient()
        except Exception as e:
            print(f"[ZEPHYR] Could not initialize Zephyr client: {e}")
            print(f"[ZEPHYR] Continuing without test steps...")

        # Format results and fetch steps in single loop
        formatted_tests = []
        steps_fetched = 0
        steps_failed = 0

        for test in similar_tests:
            # Start with basic test info
            formatted_test = {
                "key": test["key"],
                "title": test["title"],
                "similarity_score": f"{1 - test['distance']:.2f}",
                "distance": f"{test['distance']:.3f}",
                "components": test["components"],
                "labels": test["labels"],
                "description_preview": test["document"][:150] + "..."
            }

            # Try to fetch steps if Zephyr client available
            if zephyr:
                try:
                    issue_id = test['issue_id']
                    project_id = test['project_id']
                    steps = zephyr.get_test_steps(issue_id, project_id)
                    if steps:
                        formatted_test['steps'] = steps
                        formatted_test['steps_count'] = len(steps)
                        steps_fetched += 1
                except Exception as e:
                    print(f"[ZEPHYR] Failed to fetch steps for {test['key']}: {e}")
                    steps_failed += 1

            formatted_tests.append(formatted_test)

        if steps_fetched > 0:
            print(f"[ZEPHYR] Retrieved steps for {steps_fetched}/{len(similar_tests)} tests")

        self._last_search_results['manual_tests'] = formatted_tests

        return {
            "found": len(similar_tests),
            "tests": formatted_tests
        }

    def _search_postman_tests(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Search for similar Postman API tests"""
        if not self.postman_vector_store:
            return {"error": "Postman vector store unavailable"}

        query = arguments.get("query", "")
        collection = arguments.get("collection")

        similar_tests = self.postman_vector_store.search_similar_tests(
            query_text=query,
            project=collection,
            top_k=config.VECTOR_SEARCH_API_TOP_K
        )

        if not similar_tests:
            return {
                "found": 0,
                "message": "No similar API test cases found",
                "tests": []
            }

        # Dedupe by endpoint - keep best distance per endpoint
        seen = {}
        for test in similar_tests:
            endpoint = test['endpoint']
            if endpoint not in seen or test['distance'] < seen[endpoint]['distance']:
                seen[endpoint] = test

        deduped_tests = list(seen.values())

        # Sort: prioritize endpoint matches, then by distance
        query_lower = query.lower()

        def sort_key(test):
            endpoint = test['endpoint'].lower()
            query_terms = [t for t in query_lower.split() if len(t) > 3]
            matches = sum(1 for term in query_terms if term in endpoint)
            return (-matches, test['distance'])

        deduped_tests.sort(key=sort_key)

        # Format results
        formatted_tests = []
        for test in deduped_tests:
            formatted_tests.append({
                "name": test["name"],
                "collection": test["collection_name"],
                "method": test["method"],
                "endpoint": test["endpoint"],
                "folder_path": test["folder_path"],
                "similarity_score": f"{1 - test['distance']:.2f}",
                "distance": f"{test['distance']:.3f}",
                "has_test_scripts": test.get("has_test_scripts", False),
                "test_count": test.get("test_count", 0),
                "body_params": test.get("body_params", ""),
                "query_params": test.get("query_params", ""),
                "test_script": test.get("test_script", ""),
                "is_setup": test.get("is_setup", False),
                "is_teardown": test.get("is_teardown", False),
                "postman_uid": test.get("postman_uid", ""),
            })

        self._last_search_results['api_tests'] = formatted_tests

        return {
            "found": len(formatted_tests),
            "tests": formatted_tests
        }

    def _parse_response(self, response_text):
        """Extract JSON from LLM response"""
        text = response_text.strip()

        # Remove markdown code blocks if present
        if '```json' in text:
            text = text.split('```json')[1].split('```')[0]
        elif '```' in text:
            text = text.split('```')[1].split('```')[0]

        # Find JSON boundaries
        start = text.find('{')
        end = text.rfind('}')

        if start == -1 or end == -1:
            print(f"[ERROR] No JSON found in response")
            print(f"Response preview: {response_text[:200]}")
            return self._fallback_response()

        json_text = text[start:end + 1]

        try:
            return json.loads(json_text)
        except json.JSONDecodeError as e:
            print(f"[ERROR] JSON parse failed: {e}")
            print(f"Attempted to parse: {json_text[:200]}")
            return self._fallback_response()

    def _fallback_response(self):
        """Safe fallback when LLM fails"""
        return {
            'test_type': 'manual_only',
            'reasoning': 'LLM failed, needs manual review',
            'test_cases': []
        }

    # =========================================================================
    # JUDGE VALIDATION
    # =========================================================================

    def _judge_strategy(self, ticket_data: Dict[str, Any], strategy: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Call LLM judge to evaluate strategy coverage and manual test duplication.

        Returns:
            Verdict dict with 'approved', 'summary', 'feedback', etc. or None on failure.
        """
        try:
            print(f"\n  {'─' * 60}")
            print(f"  JUDGE VALIDATION")
            print(f"  {'─' * 60}")

            prompt = build_judge_prompt(ticket_data, strategy, self._last_search_results)

            response = self.provider.generate(prompt, json_output=True)
            self.token_tracker.track(response, "judge")

            if response.text:
                verdict = json.loads(response.text)

                # Log verdict details
                missing = verdict.get('missing_scenarios', [])
                incomplete = verdict.get('incomplete_tests', [])
                duplicates = verdict.get('duplicate_manual_tests', [])

                print(f"  Result: {'APPROVED' if verdict.get('approved') else 'REJECTED'}")
                print(f"  Summary: {verdict.get('summary', 'N/A')}")
                if missing:
                    print(f"  Missing scenarios: {len(missing)}")
                    for m in missing:
                        print(f"    - [{m.get('category')}] {m.get('scenario')}")
                if incomplete:
                    print(f"  Incomplete tests: {len(incomplete)}")
                    for t in incomplete:
                        print(f"    - #{t.get('test_index')}: {t.get('test_title')}")
                if duplicates:
                    print(f"  Duplicate manual tests: {len(duplicates)}")
                    for d in duplicates:
                        print(
                            f"    - #{d.get('test_index')}: {d.get('test_title')} overlaps {d.get('overlaps_with')}")

                print(f"  {'─' * 60}\n")
                return verdict

            print(f"  Judge returned empty response")
            return None

        except json.JSONDecodeError as e:
            print(f"  Judge JSON parse failed: {e}")
            return None
        except LLMRateLimitError:
            print(f"  Judge rate limited, skipping validation")
            return None
        except Exception as e:
            print(f"  Judge failed: {e}")
            return None

    def _revise_strategy(self, original_strategy: Dict[str, Any], verdict: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Ask LLM to revise strategy based on judge feedback. No tools, plain text call.

        Returns:
            Revised strategy dict or None on failure.
        """
        try:
            print(f"\n  {'─' * 60}")
            print(f"  REVISING STRATEGY")
            print(f"  {'─' * 60}")

            feedback = verdict.get('feedback', '')
            missing = verdict.get('missing_scenarios', [])
            incomplete = verdict.get('incomplete_tests', [])
            duplicates = verdict.get('duplicate_manual_tests', [])

            prompt = f"""
            You are a QA automation expert. Your previously generated test strategy was reviewed 
            by a judge and needs revision.

            # ORIGINAL STRATEGY
            {json.dumps(original_strategy, indent=2)}

            # JUDGE FEEDBACK
            {feedback}

            # SPECIFIC ISSUES TO FIX
            """

            if missing:
                prompt += f"""
            ## Missing Scenarios (ADD these)
            {json.dumps(missing, indent=2)}
            """

            if incomplete:
                prompt += f"""
            ## Incomplete Manual Tests (IMPROVE these)
            {json.dumps(incomplete, indent=2)}
            """

            if duplicates:
                prompt += f"""
            ## Duplicate Manual Tests (REMOVE these)
            {json.dumps(duplicates, indent=2)}
            """

            prompt += """
            # INSTRUCTIONS

            Revise the strategy to address ALL issues above:
            - ADD test cases for missing scenarios (manual, API, or both as suggested)
            - IMPROVE incomplete manual tests by adding the missing steps/verifications/outcomes
            - REMOVE duplicate manual tests that overlap with existing tests
            - Keep all test cases that were NOT flagged — do not remove or modify them
            - Preserve the exact same JSON structure as the original strategy

            Return ONLY valid JSON in the same format as the original strategy.
            """

            response = self.provider.generate(prompt, json_output=True)
            self.token_tracker.track(response, "revision")

            if response.text:
                revised = json.loads(response.text)

                manual_count = len(revised.get('test_cases', []))
                api_count = len(revised.get('api_test_cases', []))
                print(f"  Revised: {manual_count} manual + {api_count} API test cases")
                print(f"  {'─' * 60}\n")
                return revised

            print(f"  Revision returned empty response")
            return None

        except json.JSONDecodeError as e:
            print(f"  Revision JSON parse failed: {e}")
            return None
        except LLMRateLimitError:
            print(f"  Revision rate limited, keeping original")
            return None
        except Exception as e:
            print(f"  Revision failed: {e}")
            return None
