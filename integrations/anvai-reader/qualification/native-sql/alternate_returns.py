"""Bind independent returns answers with a valid two-query live rerun."""

import argparse
import json
from pathlib import Path

import alternate
import report
import runner


def run_returns(root, output, binary, stock, source, dest, timeout):
    """Use the normal runner and verifier for only the two timeout queries."""
    full_workload = runner.workload

    def returns_only(fixture):
        return {
            key: value
            for key, value in full_workload(fixture).items()
            if key in alternate.TIMEOUTS
        }

    for module in (runner, report, alternate):
        module.workload = returns_only

    rows = [
        json.loads(line)
        for line in (root / "stock.jsonl").read_text().splitlines()
    ]
    stock_returns = output.parent / f"{output.name}-stock.jsonl"
    # Refuse every destination before the live rerun so a rejected attempt
    # cannot leave the filtered stock file behind and block a retry.
    for path in (output, source, dest, stock_returns):
        if path.exists():
            raise SystemExit(f"refusing to overwrite {path}")
    if not dest.parent.is_dir():
        raise SystemExit(f"missing directory {dest.parent}")
    # runner.fresh() creates the output directory and its parents on a first
    # run, so create the parent here rather than rejecting a legitimate run.
    output.parent.mkdir(parents=True, exist_ok=True)
    with stock_returns.open("x") as stream:
        for row in rows:
            if row["key"] in alternate.TIMEOUTS:
                print(json.dumps(row), file=stream)

    checked = runner.run(
        root,
        output,
        binary,
        stock,
        10,
        stock_returns,
        root / "sf10-reference",
        timeout,
    )
    print(
        [(row["key"], row["result"]) for row in checked["records"]],
        flush=True,
    )
    alternate.verify(root, output, binary, source, dest, create=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "binary", "stock", "source", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--timeout", type=int, default=1800)
    run_returns(**vars(parser.parse_args()))
