# SPDX-License-Identifier: Apache-2.0
"""Compare layouts on identical rows and probe sets. Counts only, no I/O timing."""

import csv
import sys
from pathlib import Path

import numpy as np

ROWS, DIM, QUERIES, CELLS, PAGE, GROUP, K = 100_000, 128, 32, 128, 256, 16, 10


def load(root, name, n):
    data = np.fromfile(root / name, dtype="<f4", count=n * (DIM + 1)).reshape(n, -1)
    if not (data[:, 0].view("<i4") == DIM).all():
        raise ValueError("unexpected fvecs width")
    return data[:, 1:].astype(np.float64)


def squared(x, y):
    return (x * x).sum(1)[:, None] + (y * y).sum(1) - 2 * (x @ y.T)


def cluster(data):
    # One global model to isolate layout. This does not implement PAX A0.
    seeds = np.random.default_rng(17).choice(ROWS, CELLS, replace=False)
    centers = data[seeds]
    for _ in range(8):
        cell = squared(data, centers).argmin(1)
        for i in range(CELLS):
            members = data[cell == i]
            if len(members):
                centers[i] = members.mean(0)
    return centers, squared(data, centers).argmin(1)


def groups(values, width):
    return np.minimum.reduceat(values, np.arange(0, len(values), width), axis=0)


def summarize(x):
    lower, upper = groups(x, PAGE), -groups(-x, PAGE)
    start = np.arange(0, ROWS, PAGE)
    lengths = np.diff(np.append(start, ROWS))
    centers = np.add.reduceat(x, start, axis=0) / lengths[:, None]
    norms = np.linalg.norm(x - centers.repeat(lengths, axis=0), axis=1)
    return lower, upper, centers, -groups(-norms, PAGE)


def page_bounds(summary, query):
    lower, upper, centers, radius = summary
    gap = np.maximum(0, np.maximum(lower - query, query - upper))
    box = np.linalg.norm(gap, axis=1)
    ball = np.maximum(0, np.linalg.norm(centers - query, axis=1) - radius)
    return box, ball


def zones(labels, width):
    minimum = groups(labels, width)
    maximum = -groups(-labels, width)
    return np.mean(
        (
            (minimum <= np.arange(100)[:, None]) & (maximum >= np.arange(100)[:, None])
        ).sum(axis=1)
    )


def distinct_per_tenant(pages, selected):
    # Count distinct (tenant, page) pairs. Every tenant has exactly 1,000 rows.
    ordered = np.sort(np.where(selected, pages, -1), axis=1)
    return np.mean((np.diff(ordered, prepend=-1, axis=1) != 0).sum(1))


def measure(
    qid, distances, rank, page, bounds, members, zones_kept, out, layout, scope
):
    # members is either one row with all IDs, or one row per tenant.
    d = distances[members]
    truth = np.argsort(d, axis=1, kind="stable")[:, :K]
    # Best case for pruning. A scan cannot assume this threshold at startup.
    threshold = np.sqrt(np.take_along_axis(d, truth[:, -1:], axis=1)) + 1e-8
    box, ball = bounds
    pages = page[members]
    skip_box, skip_ball = box[pages] > threshold, ball[pages] > threshold
    skipped = [
        distinct_per_tenant(pages, s)
        for s in (skip_box, skip_ball, skip_box | skip_ball)
    ]
    for budget in (8, 16, 32, 64, CELLS):
        selected = rank[members] < budget
        hits = np.take_along_axis(selected, truth, axis=1).sum(axis=1)
        kept = distinct_per_tenant(pages, selected)
        segments = distinct_per_tenant(pages // GROUP, selected)
        if budget == CELLS and (
            (hits != K).any() or segments > zones_kept[0] or kept > zones_kept[1]
        ):
            raise ValueError("loss on exhaustive path")
        out.writerow(
            [
                layout,
                scope,
                qid,
                budget,
                hits.mean(),
                selected.sum(axis=1).mean(),
                segments,
                kept,
                *zones_kept,
                *skipped,
            ]
        )


def main(root):
    x = load(root, "sift_base.fvecs", ROWS)
    queries = load(root, "sift_query.fvecs", QUERIES)
    centroids, cells = cluster(x)
    tenant = np.random.default_rng(41).permutation(ROWS) % 100
    ids = np.arange(ROWS)
    # Stable sort keeps original ID as the tie breaker for every physical layout.
    members = tenant.argsort(kind="stable").reshape(100, -1)
    distances = squared(queries, x)
    probes = squared(queries, centroids).argsort(kind="stable").argsort()
    layouts = {
        "source": ids,
        "cell": np.lexsort((ids, cells)),
        "cell_tenant": np.lexsort((ids, tenant, cells)),
        "tenant": np.lexsort((ids, tenant)),
        "tenant_cell": np.lexsort((ids, cells, tenant)),
    }
    for buckets in (2, 4, 8, 16):
        layouts[f"bucket{buckets}_cell_tenant"] = np.lexsort(
            (ids, tenant, cells, tenant % buckets)
        )
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        "layout scope q probes hits rows segments pages zone_segments zone_pages box_drop ball_drop either_drop".split()
    )
    for layout, order in layouts.items():
        summary = summarize(x[order])
        page = order.argsort() // PAGE
        all_kept = (page.max() // GROUP + 1, page.max() + 1)
        tenant_kept = tuple(
            zones(tenant[order], width) for width in (PAGE * GROUP, PAGE)
        )
        for qid, query in enumerate(queries):
            bounds = page_bounds(summary, query)
            if (np.maximum(*bounds)[page] > np.sqrt(distances[qid]) + 1e-8).any():
                raise ValueError("invalid lower bound")
            for scope, permitted, kept in (
                ("all", ids[None, :], all_kept),
                ("tenant", members, tenant_kept),
            ):
                measure(
                    qid,
                    distances[qid],
                    probes[qid, cells],
                    page,
                    bounds,
                    permitted,
                    kept,
                    out,
                    layout,
                    scope,
                )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
