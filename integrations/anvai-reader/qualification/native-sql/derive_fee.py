"""Derive answers to two locked PostgreSQL returns queries without another SQL run.

This is separate supplementary evidence. A PostgreSQL timeout remains a
timeout, even if this answer agrees with the native receipt.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from urllib.parse import unquote, urlparse

FEE_SHA = "85ad09031d1f4d3768f241b784304a9c13585d1a470a78cee97be9da71d08e58"
CATALOG_SHA = "e87244fb3133bde974a03d6e12a8072e01e56d4e7954312e932bd533130bd08e"
CUSTOMER = ("c_customer_id", "c_salutation", "c_first_name", "c_last_name")
ADDRESS = (
    "ca_street_number",
    "ca_street_name",
    "ca_street_type",
    "ca_suite_number",
    "ca_city",
    "ca_county",
    "ca_state",
    "ca_zip",
    "ca_country",
    "ca_gmt_offset",
    "ca_location_type",
)


def greater_than_threshold(amount, total, n):
    """All values are integral cents. Refuse an ambiguous rounding boundary."""
    if n <= 0:
        raise ValueError("a non-null customer total implies a non-empty store")
    gap = 5 * n * amount - 6 * total
    # PostgreSQL 19 numeric.c select_div_scale uses base-10000 weights
    # and at least 16 significant decimal digits. Omitting the optional
    # decrement of the quotient weight gives a conservative lower bound.
    weight = (len(str(abs(total))) - 3) // 4 - (len(str(n)) - 1) // 4
    scale = max(2, 16 - 4 * weight)
    # AVG is in dollars. A half ULP times 1.2, then times 100 and 5*n
    # to express the comparison in integral gap units, is 300*n/10**scale.
    unit = 10**scale
    if abs(gap) * unit <= 300 * n and total * unit % (100 * n):
        raise ArithmeticError("cannot certify rounding at this boundary")
    return gap > 0


def unique(rows):
    keys = {}
    for key, value in rows:
        if key is None or key in keys:
            raise ValueError("expected unique non-null dimension keys")
        keys[key] = value
    return keys


def fee_answer(dates, stores, returns, customers):
    years, states = unique(dates), unique(stores)
    totals = defaultdict(int)
    for day, store, customer, fee in returns:
        if years.get(day) != 2000 or states.get(store) != "TN" or fee is None:
            continue
        cents = fee * 100
        if cents != int(cents):
            raise ValueError("invalid fee precision")
        totals[store, customer] += int(cents)
    # A NULL customer contributes to AVG but cannot match the final join.
    sums, counts = Counter(), Counter()
    for (store, _), value in totals.items():
        sums[store] += value
        counts[store] += 1
    chosen = Counter(
        key
        for (store, key), value in totals.items()
        if key is not None and greater_than_threshold(value, sums[store], counts[store])
    )
    ids = unique(customers)
    rows = [ids[k] for k in chosen.elements() if k in ids]
    if any(v is None or not v.isascii() for v in rows):
        raise ValueError("expected the fixture's non-null ASCII customer IDs")
    return sorted(rows)[:100], {
        "stores": len(counts),
        "nonnull_groups": len(totals),
        "before_limit": len(rows),
    }


def catalog_answer(dates, addresses, returns, customers):
    years = unique(dates)
    locations = unique((k, tuple(fields)) for k, *fields in addresses)
    state = ADDRESS.index("ca_state")
    totals = defaultdict(int)
    for day, address, customer, value in returns:
        if years.get(day) != 2001 or address not in locations or value is None:
            continue
        region = locations[address][state]
        if region is None:  # NULL = NULL is unknown in the correlated comparison.
            continue
        cents = value * 100
        if int(cents) != cents:
            raise ValueError("unexpected catalog precision")
        totals[region, customer] += int(cents)
    sums, counts = Counter(), Counter()
    for (region, _), value in totals.items():
        sums[region] += value
        counts[region] += 1
    eligible = defaultdict(list)
    for (region, customer), value in totals.items():
        if customer is not None and greater_than_threshold(
            value, sums[region], counts[region]
        ):
            eligible[customer].append(Decimal(value).scaleb(-2))
    rows = []
    seen = set()
    for k, current, *columns in customers:
        if k is None or k in seen:
            raise ValueError("invalid customer key")
        seen.add(k)
        loc = locations.get(current)
        if loc and loc[state] == "TN":
            rows.extend((*columns, *loc, v) for v in eligible.get(k, ()))

    # The reference cluster uses C collation, ASC NULLS LAST on every field.
    def order(row):
        return tuple(
            (v is None, v.encode("utf8") if isinstance(v, str) else v) for v in row
        )

    return sorted(rows, key=order)[:100], {
        "states": len(counts),
        "nonnull_groups": len(totals),
        "before_limit": len(rows),
    }


def snapshot_reader(pin, fields):
    from pyiceberg.table import StaticTable

    uri = urlparse(pin["metadata_uri"])
    if uri.scheme != "file" or uri.netloc:
        raise ValueError("requires the local Iceberg fixture")
    path = Path(unquote(uri.path))
    if hashlib.sha256(path.read_bytes()).hexdigest() != pin["metadata_sha256"]:
        raise ValueError("unexpected table metadata digest")
    table = StaticTable.from_metadata(pin["metadata_uri"])
    if str(table.metadata.table_uuid) != pin["table_uuid"]:
        raise ValueError("unexpected table UUID")
    scan = table.scan(snapshot_id=int(pin["snapshot_id"]), selected_fields=fields)
    return scan.to_arrow_batch_reader()


def snapshot_rows(pin, fields):
    count = 0
    for batch in snapshot_reader(pin, fields):
        columns = [batch.column(name).to_pylist() for name in fields]
        yield from zip(*columns, strict=True)
        count += batch.num_rows
    if count != pin["rows"]:
        raise ValueError("source count mismatch")


def derive(bindings, output, catalog=False):
    from evidence import NULL

    pins = json.loads(bindings.read_bytes())
    inputs = (
        {
            "date_dim": ("d_date_sk", "d_year"),
            "customer_address": ("ca_address_sk", *ADDRESS),
            "catalog_returns": (
                "cr_returned_date_sk",
                "cr_returning_addr_sk",
                "cr_returning_customer_sk",
                "cr_return_amt_inc_tax",
            ),
            "customer": ("c_customer_sk", "c_current_addr_sk", *CUSTOMER),
        }
        if catalog
        else {
            "date_dim": ("d_date_sk", "d_year"),
            "store": ("s_store_sk", "s_state"),
            "store_returns": (
                "sr_returned_date_sk",
                "sr_store_sk",
                "sr_customer_sk",
                "sr_fee",
            ),
            "customer": ("c_customer_sk", "c_customer_id"),
        }
    )
    data = (snapshot_rows(pins[k], v) for k, v in inputs.items())
    if catalog:
        header = [*CUSTOMER, *ADDRESS, "ctr_total_return"]
        rows, proof = catalog_answer(*data)
    else:
        header = ["c_customer_id"]
        ids, proof = fee_answer(*data)
        rows = [[x] for x in ids]
    with output.open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows([NULL if x is None else x for x in row] for row in rows)
    proof.update(
        sha=CATALOG_SHA if catalog else FEE_SHA,
        source="Python integer arithmetic over pinned Iceberg",
        metadata={k: pins[k]["metadata_sha256"] for k in inputs},
        csv_sha=hashlib.sha256(output.read_bytes()).hexdigest(),
        rows=len(rows),
    )
    with output.with_suffix(".json").open("x") as f:
        json.dump(proof, f, indent=2)
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bindings", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--catalog", action="store_true")
    args = parser.parse_args()
    print(json.dumps(derive(args.bindings, args.output, args.catalog)))
