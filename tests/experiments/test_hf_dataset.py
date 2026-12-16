"""The data set build removes the eval seed and the batch seeds from run files."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "experiments"
    / "study_scripts"
    / "hf_dataset.py"
)


@pytest.fixture(name="hf")
def _hf(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("hf_dataset", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "seed").write_text("8675309\n")
    (tmp_path / "token").write_text("tok-secret-value\n")
    monkeypatch.setattr(module, "EVAL_SEED_FILE", tmp_path / "seed")
    monkeypatch.setattr(module, "TOKEN_FILE", tmp_path / "token")
    return module


def test_clean_results_replaces_batch_seeds(hf) -> None:
    """Seed keys go; each episode gets the order of its batch instead."""
    results = {
        "eval_seed": 8675309,
        "per_episode": [
            {"solved": True, "batch_seed": 11111111111},
            {"solved": False, "batch_seed": 22222222222},
            {"solved": True, "batch_seed": 11111111111},
        ],
        "by_count": {"1": {"solve_rate": 0.5, "mean_batch_seed": 1.5e10}},
    }
    clean = hf.clean_results(results)
    assert "eval_seed" not in clean
    assert [e["batch_index"] for e in clean["per_episode"]] == [0, 1, 0]
    assert "batch_seed" not in json.dumps(clean)
    assert clean["by_count"]["1"] == {"solve_rate": 0.5}


def test_scrub_and_verify(hf, tmp_path) -> None:
    """Seeds leave text files and logs; verify finds what is left."""
    secrets = hf.Secrets()
    secrets.batch_seeds.add("11111111111")
    root = tmp_path / "run"
    (root / ".hydra").mkdir(parents=True)
    (root / ".hydra" / "config.yaml").write_text("eval_seed: 8675309\nx: 186753090\n")
    (root / "run_experiment.log").write_text(
        "batch seed 11111111111\nseed=99999999999 world 0\n"
    )
    (root / "results.json").write_text(
        json.dumps({"eval_seed": 8675309, "per_episode": [{"batch_seed": 11111111111}]})
    )
    hf.scrub_tree(root, secrets)
    assert (root / ".hydra" / "config.yaml").read_text() == (
        "eval_seed: WITHHELD\nx: 186753090\n"
    )
    log = (root / "run_experiment.log").read_text()
    assert "11111111111" not in log and "99999999999" not in log
    assert hf.verify_tree(root, secrets) == []

    (root / "notes.txt").write_text("tok-secret-value")
    (root / "b.txt").write_text("8675309")
    assert sorted(hf.verify_tree(root, secrets)) == [
        f"{root / 'b.txt'} (seed)",
        f"{root / 'notes.txt'} (token)",
    ]


def test_policy_ids(hf) -> None:
    """A run with one policy keeps its run id; K policies get -p<i>."""
    assert hf.policy_index("approach.py") == 1
    assert hf.policy_index("approach_7.py") == 7
    assert hf.policy_id("opus55/x/seed42", 1, 1) == "opus55/x/seed42"
    assert hf.policy_id("opus55-div3/x/seed42", 3, 2) == "opus55-div3/x/seed42-p2"
