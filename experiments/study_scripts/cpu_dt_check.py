"""Run one registered policy on the CPU environment with a chosen physics timestep.

Usage: python cpu_dt_check.py <run_id> <dt> <num_seeds> <count> [<count> ...]

The CPU TidyBot environment uses mujoco_utils.SIMULATION_TIMESTEP (0.0005 s) for the
scene timestep and for the physics steps per 0.1 s control step. Setting it before the
environment is built gives a CPU environment with another timestep (0.002 s = the GPU
batch default). CONTROL_SCHEDULE_TIMESTEP (0.001 s) must not be smaller than the
timestep, so it follows it; single (1-D) actions do not use it.
Prints one JSON line with the solved count for each object count.
"""

import json
import sys
import time
from pathlib import Path

from kinder.envs.dynamic3d import mujoco_utils

run_id, dt, num_seeds = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
counts = [int(c) for c in sys.argv[4:]]
mujoco_utils.SIMULATION_TIMESTEP = dt
mujoco_utils.CONTROL_SCHEDULE_TIMESTEP = max(mujoco_utils.CONTROL_SCHEDULE_TIMESTEP, dt)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.render_run import max_steps_for, open_rollout  # noqa: E402
from robocode.utils.episode import reset_for_episode, run_episode  # noqa: E402

DATA = REPO / "outputs" / "local_runs_data"
out = {"run_id": run_id, "dt": dt, "solved": {}, "steps": {}}
start = time.monotonic()
with open_rollout(DATA, run_id) as ro:
    for count in counts:
        max_steps = max_steps_for(ro, count)
        solved, steps = 0, []
        for seed in range(num_seeds):
            state, info = reset_for_episode(ro.env, seed, count)
            try:
                metrics, _, _ = run_episode(
                    ro.env, ro.approach, seed, max_steps, initial=(state, info)
                )
            except Exception as exc:  # pylint: disable=broad-exception-caught
                metrics = {"solved": False, "num_steps": -1, "crash": str(exc)[:80]}
            solved += bool(metrics.get("solved"))
            steps.append(int(metrics.get("num_steps", -1)))
        out["solved"][count] = solved
        out["steps"][count] = steps
out["n"] = num_seeds
out["wall_s"] = round(time.monotonic() - start, 1)
print("RESULT " + json.dumps(out), flush=True)
