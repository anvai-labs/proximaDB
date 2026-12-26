#!/usr/bin/env python3
"""In-memory model of the RaBitQ stage-1 cosine score on vectors of mixed length.

A model of the estimator (TD-QTIER-9), not of the engine: one centroid, a random
orthogonal rotation, no cells and no rerank. Every row starts as a unit vector, so
the true neighbours do not depend on the lengths; a share of the rows is then
scaled. It prints, for each ranking, recall@10 of a shortlist over all rows and
over the rows of ordinary length only.

    rabitq_cosine_lengths_model.py synthetic --dim 768
    rabitq_cosine_lengths_model.py corpus.parquet --column vector --dim 768

Needs numpy, and pyarrow for a Parquet corpus.
"""

from __future__ import annotations

import argparse

import numpy as np

CASES = [("all 1", 0.0, 1.0)] + [
    (f"{share:.0%} at {length}", share, length)
    for length in (0.1, 0.2, 0.25, 0.3, 0.4, 0.6)
    for share in (0.05, 0.2)
]
CASES.append(("all, 0.5 to 2", 1.0, 0.0))


def unit(rows: np.ndarray) -> np.ndarray:
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def load(args: argparse.Namespace, rng: np.random.Generator) -> np.ndarray:
    if args.corpus == "synthetic":
        private = unit(rng.standard_normal((args.rows, args.dim)).astype(np.float32))
        return unit(private[0] + 0.65 * private)
    import pyarrow.parquet as pq

    rows: list[np.ndarray] = []
    file = pq.ParquetFile(args.corpus)
    for batch in file.iter_batches(batch_size=10_000, columns=[args.column]):
        rows += [np.asarray(v, np.float32) for v in batch.column(0).to_numpy(False) if len(v) == args.dim]
        if len(rows) >= args.rows:
            break
    return unit(np.stack(rows[: args.rows]))


def top(scores: np.ndarray, count: int) -> np.ndarray:
    return np.argpartition(-scores, count, axis=1)[:, :count]


def recall(shortlist: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean([np.isin(t, s).mean() for s, t in zip(shortlist, truth)]))


def rankings(x: np.ndarray, queries: np.ndarray, rotation: np.ndarray) -> dict[str, np.ndarray]:
    """Higher is nearer. The names are those of the table in TD-QTIER-9."""
    dim = x.shape[1]
    centroid = x.mean(0)
    residual = (x - centroid) @ rotation
    signs = np.sign(residual)
    r_squared = (residual**2).sum(1)
    absolute = np.abs(residual).sum(1)
    scale = r_squared / absolute
    inv_squared = dim * r_squared / absolute**2
    inner = (queries @ centroid)[:, None] + (queries @ rotation) @ signs.T * scale
    norm = centroid @ centroid + r_squared + 2 * (signs @ (centroid @ rotation)) * scale
    error = 6 * np.sqrt(centroid @ centroid * r_squared * np.maximum(inv_squared - 1, 0) / (dim - 1))
    return {
        "before": ((queries - centroid) @ rotation) @ signs.T * scale,
        "floor": inner / np.sqrt(np.maximum(norm, error)),
        "after": inner / np.sqrt(np.hypot(np.maximum(norm, 0), error)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("corpus", help="a Parquet file, or 'synthetic'")
    parser.add_argument("--column", default="vector")
    parser.add_argument("--dim", type=int, required=True)
    parser.add_argument("--rows", type=int, default=40_000)
    parser.add_argument("--queries", type=int, default=60)
    parser.add_argument("--shortlist", type=int, default=200)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    rows = load(args, rng)
    queries, base = rows[-args.queries :], rows[: -args.queries]
    rotation = np.linalg.qr(rng.standard_normal((args.dim, args.dim)))[0].astype(np.float32)
    similarity = queries @ base.T
    truth = top(similarity, 10)
    # The code of the unit vector: L2 between unit vectors is the cosine's order.
    centroid = base.mean(0)
    residual = (base - centroid) @ rotation
    r_squared = (residual**2).sum(1)
    centred = ((queries - centroid) @ rotation) @ np.sign(residual).T
    unit_code = centred * (r_squared / np.abs(residual).sum(1)) - r_squared / 2
    print("lengths: recall@10 over all rows / over the rows of ordinary length")
    for name, share, length in CASES:
        scaled = rng.random(len(base)) < share
        lengths = np.ones(len(base), np.float32)
        lengths[scaled] = length or np.exp(rng.uniform(np.log(0.5), np.log(2), scaled.sum()))
        ordinary = similarity.copy()
        if length and share:
            ordinary[:, scaled] = -2
        ordinary_truth = top(ordinary, 10)
        scores = rankings(base * lengths[:, None], queries, rotation) | {"unit code": unit_code}
        cells = []
        for label, score in scores.items():
            shortlist = top(score, args.shortlist)
            cells.append(f"{label} {recall(shortlist, truth):.3f}/{recall(shortlist, ordinary_truth):.3f}")
        print(f"{name:14}" + "  ".join(cells), flush=True)


if __name__ == "__main__":
    main()
