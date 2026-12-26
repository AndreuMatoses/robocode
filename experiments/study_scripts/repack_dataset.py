"""Pack the data set on the Hub into few files.

    H='uv run --no-sync --with huggingface_hub python'
    S=experiments/study_scripts
    $H $S/repack_dataset.py tables --name <name>
    $H $S/repack_dataset.py upload --name <name>
    $H $S/repack_dataset.py check --name <name>

Every batch of ``hf_dataset.py`` adds five small table files, and a reader must
download each of them: the Hub limits the number of requests. ``tables`` merges the
table files of all batches into one file for each table,
``outputs/hf_dataset/<name>/data/<table>/<name>.parquet``, with the same rows.
``upload`` adds them and removes the files that they replace in one commit, so no
revision has a row twice. ``check`` downloads the new files and compares the rows.

Do this only when no run is pending (see ``eval_pending.py``) and no computer uploads.
Afterwards ``hf_dataset.py build --replace`` cannot replace a merged batch.
"""

from __future__ import annotations

import argparse
import json

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.compute as pc  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

# pylint: disable-next=import-error
from hf_dataset import (  # type: ignore[import-not-found]
    HF_REPO,
    OUT,
    PENDING_NOTE,
    TABLES,
    Secrets,
    cached_download,
    hub_files,
    verify_tree,
)

SORT_KEYS = ("environment", "run_id", "policy_id")


def merged(table: str, files: dict[str, str], revision: str) -> pa.Table:
    """The rows of all files of *table* (a column that is empty in one file takes the
    type that it has in the others)."""
    parts = [
        pq.read_table(cached_download(f, blob, revision)).replace_schema_metadata(None)
        for f, blob in sorted(files.items())
        if f.startswith(f"data/{table}/")
    ]
    whole = pa.concat_tables(parts, promote_options="permissive")
    assert whole.num_rows == sum(p.num_rows for p in parts)
    order = [("ascending", k) for k in SORT_KEYS if k in whole.column_names]
    index = pa.array(range(whole.num_rows))  # rows of one policy keep their order
    keyed = whole.append_column("_row", index)
    ranks = pc.sort_indices(keyed, [(k, o) for o, k in order] + [("_row", "ascending")])
    return whole.take(ranks)


def tables(name: str) -> None:
    """Write the merged tables of the present revision."""
    # pylint: disable-next=import-outside-toplevel,import-error
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    out = OUT / name
    if out.exists():
        raise SystemExit(f"{out} exists")
    sha = HfApi().dataset_info(HF_REPO).sha
    files = hub_files(("data",), sha)
    rows = {}
    for table in TABLES:
        whole = merged(table, files, sha)
        if table == "runs":
            notes = [n or "" for n in whole["note"].to_pylist()]
            if any(n.startswith(PENDING_NOTE) for n in notes):
                raise SystemExit("runs are pending; evaluate them first")
        path = out / "data" / table / f"{name}.parquet"
        path.parent.mkdir(parents=True)
        pq.write_table(whole, path, compression="zstd", row_group_size=20_000)
        rows[table] = whole.num_rows
        print(f"{table}: {whole.num_rows} rows, {path.stat().st_size / 1e6:.1f} MB")
    bad = verify_tree(out, Secrets())
    if bad:
        print("SECRETS FOUND; do not upload:", *bad[:20], sep="\n  ")
        raise SystemExit(1)
    (out / "merge.json").write_text(
        json.dumps({"revision": sha, "replaces": sorted(files), "rows": rows}, indent=2)
    )


def upload(name: str) -> None:
    """Add the merged files and remove the old ones in one commit."""
    # pylint: disable-next=import-outside-toplevel,import-error
    from huggingface_hub import (  # type: ignore[import-not-found]
        CommitOperationAdd,
        CommitOperationDelete,
        HfApi,
    )

    out = OUT / name
    old = json.loads((out / "merge.json").read_text())["replaces"]
    now = hub_files(("data",))
    if sorted(now) != old:
        raise SystemExit("the tables on the Hub changed; run `tables` again")
    add = [
        CommitOperationAdd(p.relative_to(out).as_posix(), str(p))
        for p in sorted(out.glob("data/*/*.parquet"))
    ]
    commit = HfApi().create_commit(
        HF_REPO,
        [*add, *(CommitOperationDelete(f) for f in old)],
        repo_type="dataset",
        commit_message=f"Merge the tables of {len(old) // len(TABLES)} batches: {name}",
    )
    print(f"uploaded: {commit.oid}")


def check(name: str) -> None:
    """Compare the rows on the Hub with the rows of the revision before the merge."""
    info = json.loads((OUT / name / "merge.json").read_text())
    before, now = hub_files(("data",), info["revision"]), hub_files(("data",))
    for table in TABLES:
        old = merged(table, before, info["revision"])
        new = merged(table, now, "main")
        same = old.schema.names == new.schema.names and old.equals(new)
        print(f"{table}: {new.num_rows} rows, {'equal' if same else 'DIFFERENT'}")
        if not same:
            raise SystemExit(1)


def main() -> None:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("command", choices=("tables", "upload", "check"))
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    {"tables": tables, "upload": upload, "check": check}[args.command](args.name)


if __name__ == "__main__":
    main()
