import os
import sys

import config


def setup_environment():
    """Create necessary directories"""
    os.makedirs('data', exist_ok=True)


def main():
    """Main entry point for the QA automation agent"""

    # Parse arguments
    mode = "plan"  # default
    run_mode = "poll"  # default
    force_full_sync = False

    for arg in sys.argv[1:]:
        if arg in ("plan", "api"):
            mode = arg
        elif arg in ("once", "poll"):
            run_mode = arg
        elif arg in ("--full-sync", "-f"):
            force_full_sync = True
        else:
            print(f"Error: Unknown argument '{arg}'")
            print("Usage: python main.py [plan|api] [once|poll] [--full-sync]")
            sys.exit(1)

    try:
        setup_environment()

        from jira_poller import JIRAPoller

        jql = config.build_jql(mode)
        poller = JIRAPoller(jql=jql, agent_mode=mode)

        if mode == "plan":
            from agents import TestPlanner
            print("Starting Test Planner...")
            poller.worker = TestPlanner(poller.jira)

        elif mode == "api":
            from agents import ApiExecutor
            print("Starting API Executor...")
            poller.worker = ApiExecutor(poller.jira)

        poller.run(run_mode, force_full_sync=force_full_sync)

    except KeyboardInterrupt:
        print("\n[INFO] Shutdown requested")
        sys.exit(0)
    except Exception as e:
        print(f"[ERROR] Failed to start: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()