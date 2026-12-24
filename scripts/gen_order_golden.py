#!/usr/bin/env python3
"""Write the golden values of `value_order::order_of`.

The table `crates/foundation/proximadb-data-model/src/value_order_golden.rs` is this
script's output and nothing else: every value is computed by Python's `decimal`
and `fractions`, which are exact, never by the code under test. Regenerate with

    python3 scripts/gen_order_golden.py crates/foundation/proximadb-data-model/src/value_order_golden.rs

and commit the two together. A test that turns red after a regeneration is a
finding about `order_of`, not a fixture to adjust.

The output is laid out as rustfmt lays it out, so `cargo fmt` leaves it as
written: rustfmt keeps an element of a long array on one line while it fits and
writes a longer one one field a line (`ONE_LINE_WIDTH` below is that width,
measured on this toolchain).
"""
import math
import random
import struct
import sys
from decimal import Decimal
from fractions import Fraction

out_path = sys.argv[1]
INF = float("inf")
NAN = float("nan")
# The widest line of an element rustfmt still keeps on one line inside a long
# array (indent included), measured with `rustfmt --check` on this table.
ONE_LINE_WIDTH = 67


def bits(f):
    return struct.unpack(">Q", struct.pack(">d", f))[0]


def finite(f):
    return f == f and f not in (INF, -INF)


def expansion(f):
    """(-1)^neg * int(digits) * 10**exp, digits with no leading or trailing zero."""
    sign, digits, exp = Decimal(f).as_tuple()
    digits = list(digits)
    while len(digits) > 1 and digits[-1] == 0:
        digits.pop()
        exp += 1
    return bool(sign), "".join(map(str, digits)), exp


def text(neg, value, exp):
    return ("-" if neg else "") + str(value) + "e" + str(exp)


def hexlit(u):
    return "0x%016x" % u


def quoted(s):
    assert '"' not in s and "\\" not in s, s
    return '"%s"' % s


def emit_tuple(fields):
    """One line while the element fits `ONE_LINE_WIDTH`, else one field a line."""
    one = "    (%s)," % ", ".join(fields)
    if len(one) <= ONE_LINE_WIDTH:
        return [one]
    return ["    ("] + ["        %s," % field for field in fields] + ["    ),"]


# ── float and its exact decimal expansion ─────────────────────────────────
fixed = [
    0.1, 0.2, 0.3, 1 / 3, 2 / 3, 0.1 + 0.2, 1.0, 2.0, 0.5, 1.5, 0.25, 1e-5,
    1e15 + 0.1, 1e16 + 2, 1e22, 1e23, 1e300, 1e-300, 123456789.123456789,
    3.141592653589793, 2.718281828459045, sys.float_info.max, 5e-324,
    2.2250738585072014e-308, 2.0 ** -1074, 2.0 ** -1022, 2.0 ** 53 + 1,
    2.0 ** 53, 9007199254740993.0, 1.5e-320, 1e-320, 0.30000000000000004,
    7.038531e-26, 2.5e-10, 1.9156918820264798e-246, 9.9e-323, 1e16, 1e19,
    123456789012345678.0, 0.7, 1.1, 100.0, 4096.0, 4503599627370497.5,
    -0.1, -1.5, -1e23, -1e300, -5e-324, -(2.0 ** -1022), -9007199254740993.0,
    -123456789.123456789, -1.5e-320,
]
rng = random.Random(20261208)
random_floats = []
while len(random_floats) < 6:
    f = struct.unpack(">d", struct.pack(">Q", rng.getrandbits(64)))[0]
    if finite(f) and f != 0.0:
        random_floats.append(f)
expansions = []
for f in fixed + random_floats:
    assert finite(f) and f != 0.0
    neg, digits, exp = expansion(f)
    value = int(digits)
    lower = value + 1 if neg else value - 1
    upper = value - 1 if neg else value + 1
    expansions.append((bits(f), text(neg, value, exp), text(neg, lower, exp), text(neg, upper, exp)))

# ── an integer against a float ────────────────────────────────────────────
ints = [0, 1, -1, 2, -2, 5, -5, 255, -256, 2 ** 53 - 1, 2 ** 53, 2 ** 53 + 1,
        2 ** 53 + 2, 2 ** 53 + 3, -(2 ** 53) - 1, 2 ** 63 - 1, -2 ** 63,
        2 ** 64 - 1, 2 ** 64, 10 ** 19, 10 ** 20, 2 ** 100, 2 ** 100 + 1,
        2 ** 100 - 1, -(2 ** 100), 2 ** 127 - 1, -2 ** 127,
        123456789012345678901234567890, -(10 ** 30) - 1]
special_floats = [0.0, -0.0, INF, -INF, NAN, 2.0 ** 127,
                  math.nextafter(2.0 ** 127, 0.0), -2.0 ** 127,
                  math.nextafter(-2.0 ** 127, 0.0), sys.float_info.max, 5e-324]
special_ints = [0, 1, -1, 2 ** 127 - 1, -2 ** 127, 2 ** 53]


def order_int_float(i, f):
    if f != f or f == INF:
        return -1
    if f == -INF:
        return 1
    a, b = Fraction(i), Fraction(f)
    return (a > b) - (a < b)


def pair_key(pair):
    """A total order on (integer, float): a NaN after every number of its integer, the two zeros apart."""
    i, f = pair
    return (i, f != f, f if f == f else 0.0, bits(f))


pairs = set()
for i in ints:
    f0 = float(i)
    for f in (f0, math.nextafter(f0, INF), math.nextafter(f0, -INF)):
        pairs.add((i, f))
for f in special_floats:
    for i in special_ints:
        pairs.add((i, f))
for _ in range(30):
    i = rng.getrandbits(128) - 2 ** 127
    f = float(i)
    for _ in range(rng.randint(0, 2)):
        f = math.nextafter(f, rng.choice([INF, -INF]))
    pairs.add((i, f))
int_vs_float = [(i, bits(f), order_int_float(i, f)) for (i, f) in sorted(pairs, key=pair_key)]

# ── a decimal against an integer, and against another decimal ─────────────
decimals = ["0", "-0.00", "1", "1.0", "1.5", "1e3", "1E+2", "007.500", "+5",
            "-2.5", "0.3", "9007199254740993", "9007199254740992", "1e40",
            "1.0000000000000000000000001", "-1e40", "3.14159", "2.5e-3",
            "1e-3", "123456789.123456789", "-0.3", "NaN", "Infinity",
            "-Infinity", "1e400", "-1e400"]
dec_ints = [0, 1, -1, 2, 3, 5, 100, 9007199254740992, 9007199254740993,
            10 ** 38, 2 ** 127 - 1, -5]
decimal_vs_int = []
for s in decimals:
    for i in dec_ints:
        d = Decimal(s)
        expected = 1 if d.is_nan() else (d > i) - (d < i)
        decimal_vs_int.append((s, i, expected))


def random_decimal():
    if rng.random() < 0.07:
        return rng.choice(["0", "-0", "0.0", "NaN", "Infinity", "-Infinity", "+inf", "nan"])
    sign = rng.choice(["", "", "-", "+"])
    whole = "".join(rng.choices("0123456789", k=rng.randint(1, 25)))
    body = whole
    if rng.random() < 0.7:
        body += "." + "".join(rng.choices("0123456789", k=rng.randint(1, 30)))
    if rng.random() < 0.5:
        body += rng.choice(["e", "E"]) + rng.choice(["", "+", "-"]) + str(rng.randint(0, 40))
    return sign + body


def order_decimal(da, db):
    if da.is_nan() and db.is_nan():
        return 0
    if da.is_nan():
        return 1
    if db.is_nan():
        return -1
    return (da > db) - (da < db)


# Decimals that share an exponent, so that their digits decide; and spellings of one value.
fixed_pairs = [
    ("1.5", "1.25"), ("-1.5", "-1.25"), ("0.5", "0.50"), ("12", "13"),
    ("2.00000000000000000001", "2"), ("9.99", "10"), ("0.001", "0.0009"),
    ("+7.0", "7"), ("3.14e2", "314"), ("1e-3", "0.001"), ("0", "-0.0"),
    ("1.0", "1.00"), ("123456789.123456789", "123456789.123456788"),
    ("0.99999999999999999999999999999995", "1"),
]
decimal_pairs = [
    (a, b, order_decimal(Decimal(a), Decimal(b))) for (a, b) in fixed_pairs
]
for _ in range(90):
    a, b = random_decimal(), random_decimal()
    decimal_pairs.append((a, b, order_decimal(Decimal(a), Decimal(b))))

# ── the Rust file ─────────────────────────────────────────────────────────
lines = [
    "//! Golden values for [`super::order_of`], computed outside this crate by",
    "//! Python's `decimal` and `fractions`, which are exact. Nothing here is",
    "//! derived from the code under test: a change in `order_of` that turns a",
    "//! test on these values red is a regression, not a fixture to refresh.",
    "//! `scripts/gen_order_golden.py` writes this file.",
    "",
]
lines.append("/// A float, its exact decimal expansion, and the value one step below and")
lines.append("/// one step above that expansion. An expansion is written `<digits>e<exponent>`:")
lines.append("/// an integer times a power of ten.")
lines.append("pub const EXPANSIONS: &[(u64, &str, &str, &str)] = &[")
for b, exact, lower, upper in expansions:
    lines += emit_tuple([hexlit(b), quoted(exact), quoted(lower), quoted(upper)])
lines += ["];", ""]
lines.append("/// An integer, the bits of a float, and the order of the integer against the")
lines.append("/// float: -1 less, 0 equal, 1 greater.")
lines.append("pub const INT_VS_FLOAT: &[(i128, u64, i8)] = &[")
for i, b, expected in int_vs_float:
    lines += emit_tuple([str(i), hexlit(b), str(expected)])
lines += ["];", ""]
lines.append("/// A decimal as text, an integer, and the order of the decimal against the")
lines.append("/// integer.")
lines.append("pub const DECIMAL_VS_INT: &[(&str, i128, i8)] = &[")
for s, i, expected in decimal_vs_int:
    lines += emit_tuple([quoted(s), str(i), str(expected)])
lines += ["];", ""]
lines.append("/// Two decimals as text, and the order of the first against the second.")
lines.append("pub const DECIMAL_PAIRS: &[(&str, &str, i8)] = &[")
for a, b, expected in decimal_pairs:
    lines += emit_tuple([quoted(a), quoted(b), str(expected)])
lines += ["];", ""]
open(out_path, "w", encoding="utf-8").write("\n".join(lines))
print("expansions", len(expansions), "| int_vs_float", len(int_vs_float),
      "| decimal_vs_int", len(decimal_vs_int), "| decimal_pairs", len(decimal_pairs),
      "| bytes", sum(len(line) + 1 for line in lines))
print("int_vs_float by outcome:", {k: sum(1 for p in int_vs_float if p[2] == k) for k in (-1, 0, 1)})
