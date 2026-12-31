"""The data set build removes the eval seed and the batch seeds from run files."""

import importlib.util
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa  # type: ignore[import-untyped]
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


def test_leave_out_dumps(hf, tmp_path, monkeypatch) -> None:
    """Large data files that git does not track stay out; everything else stays."""
    monkeypatch.setattr(hf, "MAX_UNTRACKED_BYTES", 10)
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    for name in ("table.npz", "dump.npz", "agent_log.txt"):
        (sandbox / name).write_text("x" * 50)
    (sandbox / "small.npz").write_text("x")
    subprocess.run(["git", "init", "-q"], cwd=sandbox, check=True)
    subprocess.run(["git", "add", "table.npz"], cwd=sandbox, check=True)
    staged = tmp_path / "staged"
    shutil.copytree(sandbox, staged, ignore=shutil.ignore_patterns(".git"))
    hf.leave_out_dumps(sandbox, staged)
    assert sorted(p.name for p in staged.iterdir()) == [
        "agent_log.txt",
        "left_out_files.txt",
        "small.npz",
        "table.npz",
    ]
    assert "50 dump.npz" in (staged / "left_out_files.txt").read_text()
    assert (sandbox / "dump.npz").exists()


def test_policy_ids(hf) -> None:
    """A run with one policy keeps its run id; K policies get -p<i>."""
    assert hf.policy_index("approach.py") == 1
    assert hf.policy_index("approach_7.py") == 7
    assert hf.policy_id("opus55/x/seed42", 1, 1) == "opus55/x/seed42"
    assert hf.policy_id("opus55-div3/x/seed42", 3, 2) == "opus55-div3/x/seed42-p2"


def test_pack_traces(hf, tmp_path) -> None:
    """One archive for each run; it unpacks to the trace folders, and verify reads it."""
    root, run = tmp_path / "traces", "opus55-div2/env3d/seed42"
    for pid in (f"{run}-p1", f"{run}-p2", "opus55/env3d/seed42"):
        for k in (0, 1):
            folder = root / pid / "commit7" / f"inst{k}_count3"
            folder.mkdir(parents=True)
            (folder / "trace.npz").write_bytes(pid.encode() + bytes([k]))
            (folder / "meta.json").write_text(json.dumps({"instance_seed": k}))
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*.*")}
    single = ["opus55/env3d/seed42"]
    hf.pack_traces(root, {run: [f"{run}-p1", f"{run}-p2"], single[0]: single})
    archives = sorted(p for p in root.rglob("*") if p.is_file())
    assert {p.relative_to(root).as_posix() for p in archives} == {
        "opus55-div2/env3d/seed42.zip",
        "opus55/env3d/seed42.zip",
    }
    for path in archives:
        with zipfile.ZipFile(path) as archive:
            archive.extractall(tmp_path / "out")
    out = tmp_path / "out"
    assert before == {p.relative_to(out): p.read_bytes() for p in out.rglob("*.*")}

    secrets = hf.Secrets()
    assert hf.verify_tree(root, secrets) == []
    hf.write_trace_zip(root / "x.zip", [("a/meta.json", b'{"s": 8675309}')])
    assert hf.verify_tree(root, secrets) == [f"{root / 'x.zip'}:a/meta.json (seed)"]


def test_tables_keep_the_published_format(hf) -> None:
    """A new file of a table gets the columns and types of the file on the Hub."""
    schema = pa.schema(
        [
            ("run_id", pa.large_string()),
            ("num_steps", pa.float64()),
            ("crashed", pa.bool_()),
            ("error", pa.large_string()),
        ]
    )
    frame = pd.DataFrame({"num_steps": [3, 4], "run_id": ["a", "b"]})
    table = hf.as_published(frame, schema, "episodes")
    assert table.schema.equals(schema)
    assert table.to_pylist()[1] == {
        "run_id": "b",
        "num_steps": 4.0,
        "crashed": None,
        "error": None,
    }
    with pytest.raises(SystemExit, match="new_column"):
        hf.as_published(frame.assign(new_column=1), schema, "episodes")


def test_tokens_of_a_shared_login(hf, tmp_path) -> None:
    """The placeholder of a withheld refresh token is a common word, not a secret."""
    path = tmp_path / "auth.json"
    tokens = {"access_token": "access-1", "refresh_token": hf.LOGIN_WITHHELD}
    path.write_text(json.dumps({"OPENAI_API_KEY": None, "tokens": tokens}))
    assert hf.codex_tokens([path]) == {"access-1"}
    tokens["refresh_token"] = "refresh-1"
    path.write_text(json.dumps({"tokens": tokens}))
    assert hf.codex_tokens([path]) == {"access-1", "refresh-1"}
