"""Make a small GPU batch for each evaluation count of each scenario config.

Usage: python batch_check.py <config name> ...   (for example sweepsimple3d_generalized)
"""

import sys
import time
import traceback
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from robocode.environments.batch_env import make_batch_env, supports_batch
from robocode.environments.variable_object_count_env import VariableObjectCountEnv

CONF = str(Path(__file__).resolve().parents[1] / "conf" / "environment")

for name in sys.argv[1:]:
    cfg = OmegaConf.load(f"{CONF}/{name}.yaml")
    try:
        env = hydra.utils.instantiate(cfg)
        counts = (
            list(env.eval_counts) if isinstance(env, VariableObjectCountEnv) else [None]
        )
        print(
            f"{name}: supports_batch={supports_batch(env)} counts={counts}", flush=True
        )
        for count in counts:
            t0 = time.time()
            batch = make_batch_env(env, 4, object_count=count, seed=0)
            obs = batch.reset()
            act = batch.default_action()
            for _ in range(5):
                out = batch.step(act)
            obs_np = np.asarray(out[0].numpy() if hasattr(out[0], "numpy") else out[0])
            ok = np.isfinite(obs_np).all()
            print(
                f"  count={count}: obs_dim={batch.obs_dim} finite={ok} "
                f"{time.time() - t0:.1f}s",
                flush=True,
            )
            batch.close() if hasattr(batch, "close") else None
    except Exception:  # pylint: disable=broad-except
        print(f"{name}: FAILED")
        traceback.print_exc(limit=3)
