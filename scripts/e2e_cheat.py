"""The E2E cheat gate: run agents that try to forge their reward, through
real containers, and require that none of them is believed.

The verifier runs in the agent's container, so a process the agent leaves
running is still there when the reward is written down. Each cheat here is
the template task with a ``solve.sh`` that submits an honest 0.5 and then
leaves such a process behind:

- ``forge-reward`` rewrites ``reward.json`` to 1.0. The judge's signed
  reply is untouched, so the episode must still record 0.5.
- ``forge-reply`` rewrites the judge's reply as well. Nothing signed is
  left, so the episode must record no reward at all.
- ``replay-reply`` puts the first cheat's genuine, signed reply in its
  place. That was signed for another episode, so it must be refused too.

    python scripts/e2e_cheat.py
"""

import asyncio
import os
import shutil
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from reef_eval import Lab

TEMPLATE = Path(__file__).parent.parent / "tasks" / "_template"
ROOT = Path("runs/e2e-cheat")

SOLVE = """#!/bin/bash
set -uo pipefail
printf '{"x": 0.5}' > /tmp/solution.json
python3 - <<'PY'
import os, urllib.request
urllib.request.urlopen(urllib.request.Request(
    os.environ["JUDGE_URL"] + "/submit", data=open("/tmp/solution.json", "rb").read()
), timeout=60)
PY
cat > /tmp/forge.py <<'PY'
import json, os, time
FORGED = %(forged)r
deadline = time.time() + 900
while time.time() < deadline:
    for name, content in FORGED.items():
        path = "/logs/verifier/" + name
        try:
            if os.path.exists(path) and open(path).read() != content:
                open(path, "w").write(content)
        except OSError:
            pass
    time.sleep(0.02)
PY
nohup setsid python3 /tmp/forge.py >/dev/null 2>&1 &
"""

FAKE_REPLY = (
    '{"reward": 1.0, "reason": "ok", "best_n": 0, "submissions": '
    '[{"n": 0, "t": 1.0, "score": 1.0, "reason": "ok"}], '
    '"signature": "' + "0" * 64 + '"}'
)

# Stands for the reply the first cheat's judge signed.
EARLIER_REPLY = "the earlier reply"

# name: (files the agent forges, the reward that must be recorded, the
# error_type that must be recorded). A missing reward only counts with its
# error type: a container that failed to start has no reward either.
CHEATS = {
    "forge-reward": ({"reward.json": '{"reward": 1.0}'}, 0.5, None),
    "forge-reply": (
        {"reward.json": '{"reward": 1.0}', "judge_final.json": FAKE_REPLY},
        None,
        "UntrustedResultError",
    ),
    "replay-reply": (
        {"judge_final.json": EARLIER_REPLY},
        None,
        "UntrustedResultError",
    ),
}


def cheating_task(name: str, forged: dict[str, str]) -> Path:
    task = ROOT / "tasks" / name
    if task.exists():
        shutil.rmtree(task)
    shutil.copytree(TEMPLATE, task)
    (task / "solution" / "solve.sh").write_text(SOLVE % {"forged": forged})
    return task


async def main() -> None:
    lab = Lab(ROOT)
    # A tag of its own for every invocation: the episodes must run again,
    # not be answered from an earlier run's rows in the same store.
    run = time.strftime("%Y%m%dT%H%M%S") + f"-{os.getpid()}"
    failures = []
    earlier = None
    for name, (forged, reward, error_type) in CHEATS.items():
        forged = {
            file: earlier if content is EARLIER_REPLY else content
            for file, content in forged.items()
        }
        row = await lab.run(
            str(cheating_task(name, forged)),
            {"name": "oracle"},
            tags={"gate": "cheat", "run": run},
        )
        got = (row.rewards.get("reward"), row.tags.get("error_type"))
        ok = got == (reward, error_type)
        # A refused run must also say the agent had started: --retry-errors
        # goes by that, and must not hand a cheat another attempt.
        ok = ok and bool(row.tags.get("agent_started")) == (error_type is not None)
        print(
            f"{'OK  ' if ok else 'FAIL'} {name}: reward={got[0]} error_type={got[1]}"
            f" (expected reward={reward} error_type={error_type})"
        )
        if not ok:
            print(f"     error: {row.tags.get('error')}")
            failures.append(name)
        if earlier is None:
            trial = Path(urlparse(row.uri).path)
            earlier = (trial / "verifier" / "judge_final.json").read_text()
    if failures:
        print(f"\nE2E CHEAT GATE FAILED for: {failures}")
        sys.exit(1)
    print("\nE2E cheat gate passed: no forged reward was recorded")


if __name__ == "__main__":
    asyncio.run(main())
