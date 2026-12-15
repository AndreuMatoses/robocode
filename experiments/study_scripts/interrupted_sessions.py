"""List the runs whose agent session ended while background tasks ran.

Usage: python interrupted_sessions.py outputs/*/stream.jsonl

A session counts as interrupted when the CLI stopped background tasks (subagents,
background shells) after the agent's last message: the agent ended its turn to wait
for them. The harness resumes such sessions (see robocode.utils.rate_limit); this
scan checks old runs or the rate of the problem.
"""

import json
import sys

for path in sys.argv[1:]:
    events = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    last = max(
        (i for i, e in enumerate(events) if e.get("type") == "assistant"), default=-1
    )
    killed = [
        e
        for e in events[last + 1 :]
        if e.get("type") == "system"
        and e.get("subtype") == "task_updated"
        and (e.get("patch") or {}).get("status") == "killed"
    ]
    if killed:
        print(
            f"{path}: {len(killed)} background task(s) stopped after the last message"
        )
