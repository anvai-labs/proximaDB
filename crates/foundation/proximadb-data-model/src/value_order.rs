//! The order of two values, by what they are and never by their text.

use crate::ProximaValue;
use crate::numeric_order::{DecimalRef, cmp_decimal_ref, float_order};

/// A total order over [`ProximaValue`], for `ORDER BY` and for a `WHERE`.
///
/// The single-table reader used to compare the cells' text, which is right
/// for strings and wrong for numbers: `ORDER BY id` answered 1, 2, 20, 3, 30.
///
/// The relation is an order in the mathematical sense (reflexive, antisymmetric
/// and transitive), across kinds too, which `slice::sort_by` relies on: since
/// Rust 1.81 it may panic under a comparison that is not.
///
/// * `Null` is the least value. A sort that places NULLs first or last decides
///   that before it calls `order_of`.
/// * Numbers (every integer width, floats and the decimals that parse) compare
///   by their exact value, as PostgreSQL orders them: minus infinity below
///   every finite value, plus infinity above it, a NaN above everything and
///   equal to another NaN, and the two zeros equal. A decimal against another
///   decimal is compared through its text, with nothing copied.
/// * Booleans, text, binary, UUIDs, ULIDs, dates, times and timestamps compare
///   by their value, times and timestamps by their nanoseconds whatever unit
///   each is written in. A decimal that does not parse orders by its text.
/// * An array compares element by element, a shorter prefix first; inside an
///   array a NULL comes after every other element, as in PostgreSQL.
/// * JSON orders as PostgreSQL's `jsonb`: a null, then a string, a number, a
///   boolean, an array and an object. A number compares by its value; an array
///   by its length and then element by element; an object by its number of
///   pairs and then pair by pair, its keys taken shorter first and keys of one
///   length by their bytes, as PostgreSQL stores them. A JSON value that
///   is itself an empty array is below every other value, as in PostgreSQL.
/// * Vectors, maps and structs compare deterministically within their kind.
/// * Values of two kinds keep a fixed order of kinds.
pub fn order_of(a: &ProximaValue, b: &ProximaValue) -> std::cmp::Ordering {
    use std::cmp::Ordering;

    let ka = OrderKey::from_value(a);
    let kb = OrderKey::from_value(b);
    let rank_cmp = ka.rank().cmp(&kb.rank());
    if rank_cmp != Ordering::Equal {
        return rank_cmp;
    }
    match (ka, kb) {
        (OrderKey::Null, OrderKey::Null) => Ordering::Equal,
        (OrderKey::Boolean(x), OrderKey::Boolean(y)) => x.cmp(&y),
        (OrderKey::Number(x), OrderKey::Number(y)) => cmp_numeric(&x, &y),
        (OrderKey::Text(x), OrderKey::Text(y)) => x.cmp(y),
        (OrderKey::Binary(x), OrderKey::Binary(y)) => x.cmp(y),
        (OrderKey::Uuid(x), OrderKey::Uuid(y)) => x.cmp(y),
        (OrderKey::Ulid(x), OrderKey::Ulid(y)) => x.cmp(y),
        (OrderKey::Date(x), OrderKey::Date(y)) => x.cmp(&y),
        (OrderKey::Time(x), OrderKey::Time(y)) => x.cmp(&y),
        (OrderKey::Timestamp(x), OrderKey::Timestamp(y)) => x.cmp(&y),
        (OrderKey::TimestampTz(x), OrderKey::TimestampTz(y)) => x.cmp(&y),
        (OrderKey::UnparsedDecimal(x), OrderKey::UnparsedDecimal(y)) => x.cmp(y),
        (OrderKey::BinaryVector(x), OrderKey::BinaryVector(y)) => x.cmp(y),
        (OrderKey::DenseVector(x), OrderKey::DenseVector(y)) => cmp_f32_slice(x, y),
        (OrderKey::SparseVector(ix, vx), OrderKey::SparseVector(iy, vy)) => {
            ix.cmp(iy).then_with(|| cmp_f32_slice(vx, vy))
        }
        (OrderKey::Array(x), OrderKey::Array(y)) => cmp_value_slice(x, y),
        (OrderKey::Json(x), OrderKey::Json(y)) => cmp_json_root(x, y),
        (OrderKey::Map(x), OrderKey::Map(y)) | (OrderKey::Struct(x), OrderKey::Struct(y)) => {
            cmp_map(x, y)
        }
        // Unreachable: distinct ranks returned above.
        _ => Ordering::Equal,
    }
}

enum OrderKey<'a> {
    Null,
    Boolean(bool),
    Number(Numeric<'a>),
    Text(&'a str),
    Binary(&'a [u8]),
    Uuid(&'a [u8; 16]),
    Ulid(&'a [u8; 16]),
    Date(i32),
    Time(i128),
    Timestamp(i128),
    TimestampTz(i128),
    UnparsedDecimal(&'a str),
    BinaryVector(&'a [u8]),
    DenseVector(&'a [f32]),
    SparseVector(&'a [u32], &'a [f32]),
    Array(&'a [ProximaValue]),
    Json(&'a serde_json::Value),
    Map(&'a std::collections::HashMap<String, ProximaValue>),
    Struct(&'a std::collections::HashMap<String, ProximaValue>),
}

impl<'a> OrderKey<'a> {
    /// Nanoseconds since the epoch of a date or a timestamp.
    fn instant(&self) -> Option<i128> {
        match self {
            Self::Date(days) => Some(i128::from(*days) * 86_400_000_000_000),
            Self::Timestamp(at) | Self::TimestampTz(at) => Some(*at),
            _ => None,
        }
    }

    fn from_value(value: &'a ProximaValue) -> Self {
        use ProximaValue as V;
        match value {
            V::Null => Self::Null,
            V::Boolean(b) => Self::Boolean(*b),
            V::Int8(x) => Self::Number(Numeric::Int(i128::from(*x))),
            V::Int16(x) => Self::Number(Numeric::Int(i128::from(*x))),
            V::Int32(x) => Self::Number(Numeric::Int(i128::from(*x))),
            V::Int64(x) => Self::Number(Numeric::Int(i128::from(*x))),
            V::UInt8(x) => Self::Number(Numeric::Int(i128::from(*x))),
            V::UInt16(x) => Self::Number(Numeric::Int(i128::from(*x))),
            V::UInt32(x) => Self::Number(Numeric::Int(i128::from(*x))),
            V::UInt64(x) => Self::Number(Numeric::Int(i128::from(*x))),
            V::Float16(x) | V::Float32(x) => Self::Number(Numeric::Float(f64::from(*x))),
            V::Float64(x) => Self::Number(Numeric::Float(*x)),
            V::Decimal(s) => match DecimalRef::parse(s) {
                Some(dec) => Self::Number(Numeric::Decimal(dec)),
                None => Self::UnparsedDecimal(s),
            },
            V::String(s) | V::Symbol(s) => Self::Text(s),
            V::Binary(b) => Self::Binary(b),
            V::Uuid(u) => Self::Uuid(u),
            V::ULID(u) => Self::Ulid(u),
            V::Date(d) => Self::Date(*d),
            V::Time(count, unit) => Self::Time(nanoseconds_of(*count, *unit)),
            V::Timestamp(count, unit) => Self::Timestamp(nanoseconds_of(*count, *unit)),
            V::TimestampTz(count, unit) => Self::TimestampTz(nanoseconds_of(*count, *unit)),
            V::BinaryVector(b) => Self::BinaryVector(b),
            V::DenseVector(v) => Self::DenseVector(v),
            V::SparseVector { indices, values } => Self::SparseVector(indices, values),
            V::Array(items) => Self::Array(items),
            V::Json(j) | V::Jsonb(j) => Self::Json(j),
            V::Map(m) => Self::Map(m),
            V::Struct(m) => Self::Struct(m),
        }
    }

    fn rank(&self) -> u8 {
        match self {
            Self::Null => 0,
            Self::Boolean(_) => 1,
            Self::Number(_) => 2,
            Self::Text(_) => 3,
            Self::Binary(_) => 4,
            Self::Uuid(_) => 5,
            Self::Ulid(_) => 6,
            Self::Date(_) => 7,
            Self::Time(_) => 8,
            Self::Timestamp(_) => 9,
            Self::TimestampTz(_) => 10,
            Self::UnparsedDecimal(_) => 11,
            Self::BinaryVector(_) => 12,
            Self::DenseVector(_) => 13,
            Self::SparseVector(_, _) => 14,
            Self::Array(_) => 15,
            Self::Json(_) => 16,
            Self::Map(_) => 17,
            Self::Struct(_) => 18,
        }
    }
}

#[derive(Clone, Copy)]
enum Numeric<'a> {
    Int(i128),
    Float(f64),
    Decimal(DecimalRef<'a>),
}

enum ParsedDecimal {
    NegInf,
    Finite {
        negative: bool,
        /// Significant base-10 digits (`0..=9`), no leading or trailing zeros,
        /// always non-empty. Value is `(-1)^negative * 0.d_0 d_1 ... * 10^exp10`.
        digits: Vec<u8>,
        exp10: i64,
    },
    Zero,
    PosInf,
    Nan,
}

fn cmp_numeric(a: &Numeric, b: &Numeric) -> std::cmp::Ordering {
    use Numeric as N;
    match (a, b) {
        (N::Int(x), N::Int(y)) => x.cmp(y),
        (N::Float(x), N::Float(y)) => float_order(*x, *y),
        (N::Int(x), N::Float(y)) => cmp_i128_f64(*x, *y),
        (N::Float(x), N::Int(y)) => cmp_i128_f64(*y, *x).reverse(),
        (N::Decimal(x), N::Decimal(y)) => cmp_decimal_ref(*x, *y),
        (N::Int(x), N::Decimal(y)) => cmp_decimal(&decimal_from_i128(*x), &y.into_owned()),
        (N::Decimal(x), N::Int(y)) => cmp_decimal(&x.into_owned(), &decimal_from_i128(*y)),
        (N::Float(x), N::Decimal(y)) => cmp_decimal(&decimal_from_f64(*x), &y.into_owned()),
        (N::Decimal(x), N::Float(y)) => cmp_decimal(&x.into_owned(), &decimal_from_f64(*y)),
    }
}

/// Exact mathematical comparison of an `i128` against an IEEE 754 `f64`
/// (`-inf < finite < +inf < NaN`, `+0.0 == -0.0`).
fn cmp_i128_f64(i: i128, f: f64) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    if f.is_nan() || f == f64::INFINITY {
        return Ordering::Less;
    }
    if f == f64::NEG_INFINITY {
        return Ordering::Greater;
    }
    // `i128::MIN = -2^127` and `-i128::MIN = +2^127` are exact in IEEE 754 f64.
    const MIN_I128_F64: f64 = i128::MIN as f64;
    const TWO_POW_127: f64 = -(i128::MIN as f64);
    if f < MIN_I128_F64 {
        return Ordering::Greater;
    }
    if f >= TWO_POW_127 {
        return Ordering::Less;
    }
    // `f` lies in `[-2^127, 2^127)`: `f.trunc()` is an exact integer in `i128`.
    let trunc = f.trunc();
    let ti = trunc as i128;
    let frac = f - trunc;
    i.cmp(&ti)
        .then_with(|| 0.0_f64.partial_cmp(&frac).unwrap_or(Ordering::Equal))
}

impl DecimalRef<'_> {
    /// The same decimal with its digits copied out, for the comparison that
    /// needs them: the rare one against an integer or a float.
    fn into_owned(self) -> ParsedDecimal {
        match self {
            Self::NegInf => ParsedDecimal::NegInf,
            Self::Zero => ParsedDecimal::Zero,
            Self::PosInf => ParsedDecimal::PosInf,
            Self::Nan => ParsedDecimal::Nan,
            Self::Finite {
                negative,
                exp10,
                len,
                ..
            } => ParsedDecimal::Finite {
                negative,
                digits: (0..len).map(|k| self.digit(k)).collect(),
                exp10,
            },
        }
    }
}

fn decimal_from_i128(n: i128) -> ParsedDecimal {
    if n == 0 {
        return ParsedDecimal::Zero;
    }
    let negative = n < 0;
    let mut mag = n.unsigned_abs();
    let mut digits = Vec::with_capacity(40);
    while mag > 0 {
        digits.push((mag % 10) as u8);
        mag /= 10;
    }
    let exp10 = digits.len() as i64;
    digits.reverse();
    while digits.last() == Some(&0) {
        digits.pop();
    }
    ParsedDecimal::Finite {
        negative,
        digits,
        exp10,
    }
}

/// Exact decimal expansion of an IEEE 754 `f64`, used only when comparing a
/// float cell against a decimal cell so cross-type numeric ordering is exact
/// and strictly transitive.
fn decimal_from_f64(f: f64) -> ParsedDecimal {
    if f.is_nan() {
        return ParsedDecimal::Nan;
    }
    if f == f64::INFINITY {
        return ParsedDecimal::PosInf;
    }
    if f == f64::NEG_INFINITY {
        return ParsedDecimal::NegInf;
    }
    if f == 0.0 {
        return ParsedDecimal::Zero;
    }

    let bits = f.to_bits();
    let negative = (bits >> 63) != 0;
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac_bits = bits & ((1u64 << 52) - 1);
    let (mut mantissa, mut exp2) = if exp_bits == 0 {
        (frac_bits, -1074_i32)
    } else {
        ((1u64 << 52) | frac_bits, exp_bits - 1023 - 52)
    };
    let tz = mantissa.trailing_zeros() as i32;
    mantissa >>= tz;
    exp2 += tz;

    const BASE: u64 = 1_000_000_000;
    let mut limbs: Vec<u32> = Vec::with_capacity(90);
    let mut v = mantissa;
    while v > 0 {
        limbs.push((v % BASE) as u32);
        v /= BASE;
    }
    let mul_small = |limbs: &mut Vec<u32>, factor: u64| {
        let mut carry = 0u64;
        for limb in limbs.iter_mut() {
            let prod = u64::from(*limb) * factor + carry;
            *limb = (prod % BASE) as u32;
            carry = prod / BASE;
        }
        while carry > 0 {
            limbs.push((carry % BASE) as u32);
            carry /= BASE;
        }
    };
    if exp2 > 0 {
        let mut rem = exp2 as u32;
        while rem >= 29 {
            mul_small(&mut limbs, 1u64 << 29);
            rem -= 29;
        }
        if rem > 0 {
            mul_small(&mut limbs, 1u64 << rem);
        }
    } else if exp2 < 0 {
        let mut rem = (-exp2) as u32;
        const POW5_12: u64 = 244_140_625;
        while rem >= 12 {
            mul_small(&mut limbs, POW5_12);
            rem -= 12;
        }
        if rem > 0 {
            mul_small(&mut limbs, 5u64.pow(rem));
        }
    }

    let mut digits = Vec::with_capacity(limbs.len() * 9);
    for (idx, &limb) in limbs.iter().rev().enumerate() {
        let mut buf = [0u8; 9];
        let mut x = limb;
        for slot in buf.iter_mut().rev() {
            *slot = (x % 10) as u8;
            x /= 10;
        }
        if idx == 0 {
            let first = buf.iter().position(|&d| d != 0).unwrap_or(buf.len());
            digits.extend_from_slice(&buf[first..]);
        } else {
            digits.extend_from_slice(&buf);
        }
    }
    let total_digits = digits.len() as i64;
    while digits.last() == Some(&0) {
        digits.pop();
    }
    let exp10 = if exp2 < 0 {
        total_digits + i64::from(exp2)
    } else {
        total_digits
    };
    ParsedDecimal::Finite {
        negative,
        digits,
        exp10,
    }
}

fn cmp_decimal(a: &ParsedDecimal, b: &ParsedDecimal) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let tier = |d: &ParsedDecimal| -> u8 {
        match d {
            ParsedDecimal::NegInf => 0,
            ParsedDecimal::Finite { negative: true, .. } => 1,
            ParsedDecimal::Zero => 2,
            ParsedDecimal::Finite {
                negative: false, ..
            } => 3,
            ParsedDecimal::PosInf => 4,
            ParsedDecimal::Nan => 5,
        }
    };
    let t = tier(a).cmp(&tier(b));
    if t != Ordering::Equal {
        return t;
    }
    match (a, b) {
        (
            ParsedDecimal::Finite {
                negative: true,
                digits: da,
                exp10: ea,
            },
            ParsedDecimal::Finite {
                negative: true,
                digits: db,
                exp10: eb,
            },
        ) => eb.cmp(ea).then_with(|| db.cmp(da)),
        (
            ParsedDecimal::Finite {
                negative: false,
                digits: da,
                exp10: ea,
            },
            ParsedDecimal::Finite {
                negative: false,
                digits: db,
                exp10: eb,
            },
        ) => ea.cmp(eb).then_with(|| da.cmp(db)),
        _ => Ordering::Equal,
    }
}

/// A time or a timestamp in nanoseconds, in a width no unit overflows.
pub fn nanoseconds_of(count: i64, unit: crate::TimeUnit) -> i128 {
    i128::from(count) * i128::from(unit.nanoseconds())
}

fn cmp_f32_slice(a: &[f32], b: &[f32]) -> std::cmp::Ordering {
    for (x, y) in a.iter().zip(b.iter()) {
        let c = float_order(f64::from(*x), f64::from(*y));
        if c != std::cmp::Ordering::Equal {
            return c;
        }
    }
    a.len().cmp(&b.len())
}

fn cmp_value_slice(a: &[ProximaValue], b: &[ProximaValue]) -> std::cmp::Ordering {
    use ProximaValue as V;
    use std::cmp::Ordering;
    for (x, y) in a.iter().zip(b.iter()) {
        let by_element = match (x, y) {
            (V::Null, V::Null) => Ordering::Equal,
            (V::Null, _) => Ordering::Greater,
            (_, V::Null) => Ordering::Less,
            _ => order_of(x, y),
        };
        if by_element != Ordering::Equal {
            return by_element;
        }
    }
    a.len().cmp(&b.len())
}

/// Two JSON values as PostgreSQL orders `jsonb` inside a value: a null first,
/// then a string, a number, a boolean, an array and an object; two of one kind
/// by their value. An array of a different length comes before a longer one,
/// whatever either holds.
fn cmp_json(a: &serde_json::Value, b: &serde_json::Value) -> std::cmp::Ordering {
    use serde_json::Value as J;
    use std::cmp::Ordering;
    let kind = |v: &J| -> u8 {
        match v {
            J::Null => 0,
            J::String(_) => 1,
            J::Number(_) => 2,
            J::Bool(_) => 3,
            J::Array(_) => 4,
            J::Object(_) => 5,
        }
    };
    let by_kind = kind(a).cmp(&kind(b));
    if by_kind != Ordering::Equal {
        return by_kind;
    }
    match (a, b) {
        (J::String(x), J::String(y)) => x.cmp(y),
        (J::Number(x), J::Number(y)) => cmp_numeric(&json_number(x), &json_number(y)),
        (J::Bool(x), J::Bool(y)) => x.cmp(y),
        (J::Array(x), J::Array(y)) => {
            // PostgreSQL orders two arrays of different lengths by the length.
            let by_len = x.len().cmp(&y.len());
            if by_len != Ordering::Equal {
                return by_len;
            }
            for (x, y) in x.iter().zip(y.iter()) {
                let by_element = cmp_json(x, y);
                if by_element != Ordering::Equal {
                    return by_element;
                }
            }
            Ordering::Equal
        }
        (J::Object(x), J::Object(y)) => cmp_json_object(x, y),
        _ => Ordering::Equal,
    }
}

/// Two JSON values as PostgreSQL orders `jsonb` when each is a value of its
/// own: at the root an empty array is below every other value. Inside a value
/// PostgreSQL has no such rule, so an empty array there takes its place among
/// the arrays.
fn cmp_json_root(a: &serde_json::Value, b: &serde_json::Value) -> std::cmp::Ordering {
    use serde_json::Value as J;
    use std::cmp::Ordering;
    let empty_array = |v: &J| matches!(v, J::Array(items) if items.is_empty());
    match (empty_array(a), empty_array(b)) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => cmp_json(a, b),
    }
}

/// Two JSON objects as PostgreSQL orders them: the one with fewer pairs
/// first, then pair by pair in the order PostgreSQL stores the keys (the
/// shorter key first), each key by its bytes and then the value under it.
fn cmp_json_object(
    a: &serde_json::Map<String, serde_json::Value>,
    b: &serde_json::Map<String, serde_json::Value>,
) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let by_len = a.len().cmp(&b.len());
    if by_len != Ordering::Equal {
        return by_len;
    }
    let a = sorted_pairs(a);
    let b = sorted_pairs(b);
    for ((key_a, value_a), (key_b, value_b)) in a.iter().zip(b.iter()) {
        let by_pair = key_a.cmp(key_b).then_with(|| cmp_json(value_a, value_b));
        if by_pair != Ordering::Equal {
            return by_pair;
        }
    }
    Ordering::Equal
}

/// A JSON object's pairs in the order PostgreSQL's `jsonb` stores them and
/// walks them when it compares two objects: the shorter key first, keys of
/// one length by their bytes.
fn sorted_pairs(m: &serde_json::Map<String, serde_json::Value>) -> Vec<(&str, &serde_json::Value)> {
    let mut pairs: Vec<(&str, &serde_json::Value)> =
        m.iter().map(|(k, v)| (k.as_str(), v)).collect();
    pairs.sort_unstable_by_key(|(k, _)| (k.len(), *k));
    pairs
}

/// A JSON number for the numeric comparison: an integer of either width, or
/// a float.
fn json_number(n: &serde_json::Number) -> Numeric<'static> {
    if let Some(i) = n.as_i64() {
        Numeric::Int(i128::from(i))
    } else if let Some(u) = n.as_u64() {
        Numeric::Int(i128::from(u))
    } else {
        Numeric::Float(n.as_f64().unwrap_or(f64::NAN))
    }
}

fn cmp_map(
    a: &std::collections::HashMap<String, ProximaValue>,
    b: &std::collections::HashMap<String, ProximaValue>,
) -> std::cmp::Ordering {
    let mut ka: Vec<(&str, &ProximaValue)> = a.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut kb: Vec<(&str, &ProximaValue)> = b.iter().map(|(k, v)| (k.as_str(), v)).collect();
    ka.sort_unstable_by_key(|(k, _)| *k);
    kb.sort_unstable_by_key(|(k, _)| *k);
    for ((k1, v1), (k2, v2)) in ka.iter().zip(kb.iter()) {
        let c = k1.cmp(k2).then_with(|| order_of(v1, v2));
        if c != std::cmp::Ordering::Equal {
            return c;
        }
    }
    ka.len().cmp(&kb.len())
}

/// [`order_of`] where the two are of one kind (any two numbers are): the
/// answer a comparison operator reads. `None` across kinds, where `order_of`
/// orders the kinds and a comparison has no answer.
///
/// Where one of two numbers is a float, PostgreSQL's operators compare both as
/// `double precision`, so `9007199254740993 = 9007199254740992::float8` is
/// true; `order_of` alone keeps the two apart, which an ORDER BY needs. A date
/// against a timestamp is that day's midnight.
pub fn order_within_kind(a: &ProximaValue, b: &ProximaValue) -> Option<std::cmp::Ordering> {
    let is_float = |value: &ProximaValue| {
        matches!(
            value,
            ProximaValue::Float16(_) | ProximaValue::Float32(_) | ProximaValue::Float64(_)
        )
    };
    if (is_float(a) || is_float(b))
        && let (Some(a), Some(b)) = (as_double(a), as_double(b))
    {
        return Some(order_of(
            &ProximaValue::Float64(a),
            &ProximaValue::Float64(b),
        ));
    }
    let (a_key, b_key) = (OrderKey::from_value(a), OrderKey::from_value(b));
    if let (Some(a), Some(b)) = (a_key.instant(), b_key.instant()) {
        return Some(a.cmp(&b));
    }
    (a_key.rank() == b_key.rank()).then(|| order_of(a, b))
}

/// A number as the nearest double; `None` for any other value.
fn as_double(value: &ProximaValue) -> Option<f64> {
    match (OrderKey::from_value(value), value) {
        (OrderKey::Number(Numeric::Int(value)), _) => Some(value as f64),
        (OrderKey::Number(Numeric::Float(value)), _) => Some(value),
        (OrderKey::Number(Numeric::Decimal(_)), ProximaValue::Decimal(text)) => {
            text.trim().parse().ok()
        }
        _ => None,
    }
}

#[cfg(test)]
mod order_tests {
    use super::*;
    use crate::TimeUnit;

    /// PostgreSQL 19.0's answers: a float operand makes the comparison one of
    /// doubles, and no other pair of numbers is rounded.
    #[test]
    fn a_comparison_with_a_float_is_one_of_doubles() {
        use ProximaValue as V;
        use std::cmp::Ordering::{Equal, Greater, Less};

        for (a, b, expected) in [
            (
                V::Int64(9_007_199_254_740_993),
                V::Float64(9_007_199_254_740_992.0),
                Equal,
            ),
            (
                V::Decimal("9007199254740993".into()),
                V::Float64(9_007_199_254_740_992.0),
                Equal,
            ),
            (V::Decimal("0.10".into()), V::Float64(0.1), Equal),
            (V::Decimal("0.10".into()), V::Float32(0.1), Less),
            (V::Float32(1.1), V::Float64(1.1), Greater),
            (
                V::Int64(9_007_199_254_740_993),
                V::Int64(9_007_199_254_740_992),
                Greater,
            ),
            (
                V::Decimal("9007199254740993".into()),
                V::Int64(9_007_199_254_740_992),
                Greater,
            ),
            (V::Int64(1), V::Float64(f64::NAN), Less),
        ] {
            assert_eq!(order_within_kind(&a, &b), Some(expected), "{a:?} {b:?}");
            assert_eq!(
                order_within_kind(&b, &a),
                Some(expected.reverse()),
                "{b:?} {a:?}"
            );
        }
        assert_eq!(
            order_within_kind(&V::Float64(1.0), &V::String("1".into())),
            None
        );
    }

    /// `ORDER BY` compares values, not their text.
    ///
    /// Fails at the first assertion if numbers are compared as text.
    #[test]
    fn order_is_by_value_not_by_text() {
        use ProximaValue as V;
        use std::cmp::Ordering::{Equal, Greater, Less};

        // Integers of any width: 2 is less than 10, and exactly so beyond
        // the range a float keeps whole.
        assert_eq!(order_of(&V::Int32(2), &V::Int32(10)), Less);
        assert_eq!(order_of(&V::Int64(10), &V::Int32(2)), Greater);
        assert_eq!(order_of(&V::UInt8(255), &V::Int16(-1)), Greater);
        assert_eq!(
            order_of(
                &V::Int64(9_007_199_254_740_993),
                &V::Int64(9_007_199_254_740_992)
            ),
            Greater
        );
        // An integer and a float, two floats, a decimal.
        assert_eq!(order_of(&V::Float64(1.5), &V::Int64(2)), Less);
        assert_eq!(order_of(&V::Int64(2), &V::Float32(2.0)), Equal);
        assert_eq!(order_of(&V::Decimal("2.5".into()), &V::Int32(3)), Less);
        assert_eq!(
            order_of(&V::Decimal("10".into()), &V::Decimal("9.5".into())),
            Greater
        );
        // Two decimals that share an exponent: their digits decide, and a
        // trailing zero or a plus sign makes no difference.
        assert_eq!(
            order_of(&V::Decimal("1.5".into()), &V::Decimal("1.25".into())),
            Greater
        );
        assert_eq!(
            order_of(&V::Decimal("-1.5".into()), &V::Decimal("-1.25".into())),
            Less
        );
        assert_eq!(
            order_of(&V::Decimal("0.5".into()), &V::Decimal("0.50".into())),
            Equal
        );
        assert_eq!(
            order_of(&V::Decimal("+7.0".into()), &V::Decimal("7".into())),
            Equal
        );
        // As PostgreSQL: NaN is greatest, and the two zeros are equal.
        assert_eq!(
            order_of(&V::Float64(f64::NAN), &V::Float64(f64::INFINITY)),
            Greater
        );
        assert_eq!(
            order_of(&V::Float64(f64::NAN), &V::Float64(f64::NAN)),
            Equal
        );
        assert_eq!(order_of(&V::Float64(f64::NEG_INFINITY), &V::Int32(0)), Less);
        assert_eq!(order_of(&V::Float64(0.0), &V::Float64(-0.0)), Equal);
        // A decimal that does not parse orders after numeric values and by text among unparsed decimals.
        assert_eq!(
            order_of(&V::Decimal("x".into()), &V::Decimal("10".into())),
            Greater
        );
        assert_eq!(
            order_of(&V::Decimal("a".into()), &V::Decimal("b".into())),
            Less
        );
        // By value: booleans, dates, bytes.
        assert_eq!(order_of(&V::Boolean(false), &V::Boolean(true)), Less);
        assert_eq!(order_of(&V::Date(2), &V::Date(10)), Less);
        assert_eq!(
            order_of(&V::Binary(vec![1, 255]), &V::Binary(vec![2, 0])),
            Less
        );
        // A time and a timestamp by their nanoseconds, whatever the unit.
        assert_eq!(
            order_of(
                &V::Time(1, TimeUnit::Second),
                &V::Time(999, TimeUnit::Millisecond)
            ),
            Greater
        );
        assert_eq!(
            order_of(
                &V::Time(1, TimeUnit::Second),
                &V::Time(1_000, TimeUnit::Millisecond)
            ),
            Equal
        );
        assert_eq!(
            order_of(
                &V::TimestampTz(-1, TimeUnit::Second),
                &V::TimestampTz(1, TimeUnit::Nanosecond)
            ),
            Less
        );
        // Strings keep the text's order, and NULL sorts before every value.
        assert_eq!(
            order_of(&V::String("10".into()), &V::String("2".into())),
            Less
        );
        assert_eq!(order_of(&V::Null, &V::Int32(-5)), Less);
        assert_eq!(order_of(&V::Int32(5), &V::Null), Greater);
        // Two values of different kinds keep the order of kinds; JSON numbers,
        // like every other number, compare by their value.
        assert_eq!(order_of(&V::Boolean(true), &V::String("zzz".into())), Less);
        assert_eq!(
            order_of(
                &V::Json(serde_json::json!(10)),
                &V::Json(serde_json::json!(9))
            ),
            Greater
        );
        // Exact precision across integers, floats, and arbitrary-precision decimals.
        assert_eq!(
            order_of(
                &V::Int64(9_007_199_254_740_993),
                &V::Float64(9_007_199_254_740_992.0)
            ),
            Greater
        );
        assert_eq!(
            order_of(
                &V::Decimal("9007199254740993".into()),
                &V::Decimal("9007199254740992".into())
            ),
            Greater
        );
        assert_eq!(
            order_of(
                &V::Decimal("1000000000000000000.02".into()),
                &V::Decimal("1000000000000000000.01".into())
            ),
            Greater
        );
        assert_eq!(order_of(&V::Decimal("-0.00".into()), &V::Int32(0)), Equal);
        assert_eq!(
            order_of(&V::Decimal("1.50".into()), &V::Float64(1.5)),
            Equal
        );
        assert_eq!(
            order_of(&V::Decimal("NaN".into()), &V::Float64(f64::INFINITY)),
            Greater
        );
        assert_eq!(
            order_of(&V::Decimal("NaN".into()), &V::Float64(f64::NAN)),
            Equal
        );
        assert_eq!(
            order_of(&V::Decimal("-Infinity".into()), &V::Int64(i64::MIN)),
            Less
        );
        assert_eq!(order_of(&V::UInt64(u64::MAX), &V::Float64(1e300)), Less);
        assert_eq!(
            order_of(&V::Array(vec![V::Int32(2)]), &V::Array(vec![V::Int32(10)])),
            Less
        );
        // An array compares element by element, and inside it a NULL comes last.
        assert_eq!(
            order_of(&V::Array(vec![V::Null]), &V::Array(vec![V::Int32(1)])),
            Greater
        );
        assert_eq!(
            order_of(&V::Array(vec![V::Null]), &V::Array(vec![V::Null])),
            Equal
        );
        assert_eq!(
            order_of(
                &V::Array(vec![V::Int32(1)]),
                &V::Array(vec![V::Int32(1), V::Null])
            ),
            Less
        );

        // JSON as PostgreSQL orders jsonb: a null, a string, a number, a
        // boolean, an array, an object; a number by its value.
        let json = |v: serde_json::Value| V::Json(v);
        assert_eq!(
            order_of(
                &json(serde_json::json!(null)),
                &json(serde_json::json!("a"))
            ),
            Less
        );
        assert_eq!(
            order_of(&json(serde_json::json!("10")), &json(serde_json::json!(9))),
            Less
        );
        assert_eq!(
            order_of(&json(serde_json::json!(9)), &json(serde_json::json!(false))),
            Less
        );
        assert_eq!(
            order_of(
                &json(serde_json::json!(false)),
                &json(serde_json::json!(true))
            ),
            Less
        );
        // A boolean comes before an array that holds anything.
        assert_eq!(
            order_of(
                &json(serde_json::json!(true)),
                &json(serde_json::json!([null]))
            ),
            Less
        );
        assert_eq!(
            order_of(&json(serde_json::json!([])), &json(serde_json::json!({}))),
            Less
        );
        assert_eq!(
            order_of(
                &json(serde_json::json!([1, 10])),
                &json(serde_json::json!([1, 9]))
            ),
            Greater
        );
        assert_eq!(
            order_of(
                &json(serde_json::json!([1])),
                &json(serde_json::json!([1, null]))
            ),
            Less
        );
        // An object: fewer pairs first, then its keys in order and their values.
        // The order its keys were written in does not matter.
        assert_eq!(
            order_of(
                &json(serde_json::json!({"a": 1})),
                &json(serde_json::json!({"a": 1, "b": 2}))
            ),
            Less
        );
        assert_eq!(
            order_of(
                &json(serde_json::json!({"a": 2, "b": 1})),
                &json(serde_json::json!({"a": 1, "b": 9}))
            ),
            Greater
        );
        assert_eq!(
            order_of(
                &json(serde_json::json!({"a": 1, "b": 2})),
                &json(serde_json::json!({"b": 2, "a": 1}))
            ),
            Equal
        );
        // Two arrays of different lengths: the shorter first, whatever either
        // holds; two of one length: element by element.
        assert_eq!(
            order_of(
                &json(serde_json::json!([true])),
                &json(serde_json::json!([null, 1]))
            ),
            Less
        );
        assert_eq!(
            order_of(
                &json(serde_json::json!([2])),
                &json(serde_json::json!([1, 1]))
            ),
            Less
        );
        assert_eq!(
            order_of(
                &json(serde_json::json!([null])),
                &json(serde_json::json!([0]))
            ),
            Less
        );
        assert_eq!(
            order_of(
                &json(serde_json::json!([1, null])),
                &json(serde_json::json!([1, []]))
            ),
            Less
        );
        // A JSON value that is itself an empty array is below every other value.
        assert_eq!(
            order_of(&json(serde_json::json!([])), &json(serde_json::json!(null))),
            Less
        );
        assert_eq!(
            order_of(&json(serde_json::json!([])), &json(serde_json::json!({}))),
            Less
        );
        assert_eq!(
            order_of(&json(serde_json::json!([])), &json(serde_json::json!([]))),
            Equal
        );
    }

    /// PostgreSQL 14.25's order of these JSON values, read on 2026-12-09 with
    /// `ORDER BY v::jsonb`. Strings a collation could order differently are
    /// left out: JSON strings compare by their bytes here.
    ///
    /// The answers are recorded here, so the test needs no PostgreSQL. To read
    /// them again, on the PostgreSQL you target:
    ///
    /// ```sql
    /// SELECT string_agg(v, chr(10) ORDER BY v::jsonb)
    /// FROM unnest(ARRAY[<the values below, as quoted text>]::text[]) AS v;
    /// ```
    ///
    /// One value per line comes back, least first. A different answer is a
    /// finding about this order, not a fixture to refresh quietly.
    const POSTGRESQL_JSONB_ORDER: &[&str] = &[
        "[]",
        "null",
        "\"\"",
        "\"a\"",
        "\"ab\"",
        "\"abc\"",
        "\"b\"",
        "-1e300",
        "-1",
        "0",
        "0.5",
        "2",
        "3.14159",
        "10",
        "1000",
        "100000000000000000000",
        "false",
        "true",
        "[null]",
        "[0]",
        "[2]",
        "[true]",
        "[[1]]",
        "[[[]]]",
        "[{}]",
        "[{\"a\":1}]",
        "[{\"ab\":1,\"b\":1}]",
        "[{\"aa\":1,\"c\":1}]",
        "[null,1]",
        "[0,9]",
        "[1,1]",
        "[1,2]",
        "[1,[]]",
        "[[],1]",
        "[[1],[5]]",
        "{}",
        "{\"a\":null}",
        "{\"a\":1}",
        "{\"a\":2}",
        "{\"a\":[]}",
        "{\"a\":[1]}",
        "{\"a\":{}}",
        "{\"aa\":1}",
        "{\"abc\":1}",
        "{\"b\":1}",
        "{\"x\":{\"ab\":1,\"b\":1}}",
        "{\"x\":{\"aa\":1,\"c\":1}}",
        "{\"a\":1,\"b\":2}",
        "{\"a\":2,\"b\":1}",
        "{\"zz\":1,\"a\":9}",
        "{\"b\":0,\"c\":0}",
        "{\"b\":1,\"aa\":2}",
        "{\"ab\":1,\"b\":1}",
        "{\"aa\":1,\"c\":1}",
        "{\"x\":1,\"y\":2,\"z\":3}",
    ];

    /// JSON orders as PostgreSQL orders `jsonb`: these values, sorted from
    /// the reverse of PostgreSQL's order, come back in PostgreSQL's order.
    #[test]
    fn json_orders_as_postgresql_orders_jsonb() {
        let parse =
            |s: &str| serde_json::from_str::<serde_json::Value>(s).expect("the golden JSON parses");
        let want: Vec<String> = POSTGRESQL_JSONB_ORDER
            .iter()
            .map(|s| parse(s).to_string())
            .collect();
        let mut values: Vec<ProximaValue> = POSTGRESQL_JSONB_ORDER
            .iter()
            .rev()
            .map(|s| ProximaValue::Json(parse(s)))
            .collect();
        values.sort_by(order_of);
        let got: Vec<String> = values
            .iter()
            .map(|v| match v {
                ProximaValue::Json(v) => v.to_string(),
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(got, want);
    }

    /// `order_of` satisfies reflexivity, antisymmetry, and transitivity on
    /// every triple across all `ProximaValue` variants, so `slice::sort_by`
    /// can never panic on an ordering violation.
    #[test]
    fn order_of_is_a_strict_weak_ordering_across_all_variants() {
        use ProximaValue as V;
        use std::cmp::Ordering;
        use std::collections::HashMap;

        let mut map_a = HashMap::new();
        map_a.insert("a".to_string(), V::Int32(2));
        map_a.insert("b".to_string(), V::Int32(10));
        let mut map_b = HashMap::new();
        map_b.insert("b".to_string(), V::Int32(10));
        map_b.insert("a".to_string(), V::Int32(2));
        let mut map_c = HashMap::new();
        map_c.insert("a".to_string(), V::Int32(10));

        let corpus = vec![
            V::Null,
            V::Boolean(false),
            V::Boolean(true),
            V::Float64(f64::NEG_INFINITY),
            V::Decimal("-Infinity".into()),
            V::Float64(-1e300),
            V::Int64(i64::MIN),
            V::Int8(-10),
            V::Int16(-2),
            V::Decimal("-0.5".into()),
            V::Float64(-0.0),
            V::Int32(0),
            V::Decimal("0.00".into()),
            V::Float64(0.0),
            V::Float64(f64::MIN_POSITIVE),
            V::Float64(f64::from_bits(1)), // smallest subnormal
            V::Decimal("0.1".into()),
            V::Float64(0.1),
            V::Float16(1.5),
            V::Float32(0.5),
            V::Decimal("1.50".into()),
            V::UInt8(2),
            V::UInt16(10),
            V::UInt32(20),
            V::Int64(9_007_199_254_740_992),
            V::Float64(9_007_199_254_740_992.0),
            V::Int64(9_007_199_254_740_993),
            V::Decimal("9007199254740993".into()),
            V::UInt64(u64::MAX),
            V::Float64(f64::MAX),
            V::Decimal("1e400".into()),
            V::Float64(f64::INFINITY),
            V::Decimal("Infinity".into()),
            V::Float64(f64::NAN),
            V::Decimal("NaN".into()),
            V::String("10".into()),
            V::Symbol("2".into()),
            V::Binary(vec![1, 255]),
            V::Uuid([0; 16]),
            V::ULID([1; 16]),
            V::Date(-1),
            V::Date(10),
            V::Time(999, TimeUnit::Millisecond),
            V::Time(1, TimeUnit::Second),
            V::Timestamp(1, TimeUnit::Second),
            V::TimestampTz(1, TimeUnit::Nanosecond),
            V::Decimal("not-a-number".into()),
            V::Decimal("zzz".into()),
            V::BinaryVector(vec![0xff]),
            V::DenseVector(vec![1.0, f32::NAN]),
            V::SparseVector {
                indices: vec![0, 2],
                values: vec![1.0, 2.0],
            },
            V::Array(vec![V::Int32(2)]),
            V::Array(vec![V::Int32(10)]),
            V::Array(vec![V::Null]),
            V::Json(serde_json::json!({"k": 1})),
            V::Jsonb(serde_json::json!({"k": 2})),
            V::Json(serde_json::json!({"a": 1, "b": 2})),
            V::Json(serde_json::json!({"b": 2, "a": 1})),
            V::Json(serde_json::json!([])),
            V::Json(serde_json::json!([true])),
            V::Json(serde_json::json!([null, 1])),
            V::Json(serde_json::json!([1, []])),
            V::Map(map_a),
            V::Map(map_b),
            V::Struct(map_c),
        ];

        for (i, a) in corpus.iter().enumerate() {
            assert_eq!(order_of(a, a), Ordering::Equal, "reflexivity failed at {i}");
            for (j, b) in corpus.iter().enumerate() {
                let ab = order_of(a, b);
                let ba = order_of(b, a);
                assert_eq!(ab, ba.reverse(), "antisymmetry failed for ({i}, {j})");
                for (k, c) in corpus.iter().enumerate() {
                    let bc = order_of(b, c);
                    let ac = order_of(a, c);
                    if ab != Ordering::Greater && bc != Ordering::Greater {
                        assert_ne!(
                            ac,
                            Ordering::Greater,
                            "transitivity of <= failed for ({i}, {j}, {k}): {a:?} <= {b:?} <= {c:?} but {a:?} > {c:?}"
                        );
                    }
                    if ab == Ordering::Equal && bc == Ordering::Equal {
                        assert_eq!(
                            ac,
                            Ordering::Equal,
                            "transitivity of == failed for ({i}, {j}, {k}): {a:?} == {b:?} == {c:?} but {ac:?}"
                        );
                    }
                    if (ab == Ordering::Less && bc != Ordering::Greater)
                        || (ab != Ordering::Greater && bc == Ordering::Less)
                    {
                        assert_eq!(
                            ac,
                            Ordering::Less,
                            "strict transitivity failed for ({i}, {j}, {k}): {a:?}, {b:?}, {c:?}"
                        );
                    }
                }
            }
        }

        // Sort reversed and interleaved copies with driftsort (panics in Rust 2024 on bad Ord).
        let mut rev: Vec<ProximaValue> = corpus.iter().rev().cloned().collect();
        rev.sort_by(order_of);
        for pair in rev.windows(2) {
            assert_ne!(order_of(&pair[0], &pair[1]), Ordering::Greater);
        }
    }

    #[test]
    fn order_matches_exact_golden_vectors() {
        use ProximaValue as V;
        use std::cmp::Ordering::{Equal, Greater, Less};

        let to_ord = |code: i8| match code {
            -1 => Less,
            0 => Equal,
            1 => Greater,
            other => panic!("unexpected golden ordering code {other}"),
        };

        for &(bits, exact, lower, upper) in super::order_golden::EXPANSIONS {
            let f = f64::from_bits(bits);
            assert_eq!(
                order_of(&V::Float64(f), &V::Decimal(exact.into())),
                Equal,
                "float {f} ({bits:#018x}) must equal its exact expansion {exact}"
            );
            assert_eq!(
                order_of(&V::Float64(f), &V::Decimal(lower.into())),
                Greater,
                "float {f} ({bits:#018x}) must be greater than lower bracket {lower}"
            );
            assert_eq!(
                order_of(&V::Float64(f), &V::Decimal(upper.into())),
                Less,
                "float {f} ({bits:#018x}) must be less than upper bracket {upper}"
            );
        }

        for &(i, bits, want) in super::order_golden::INT_VS_FLOAT {
            let f = f64::from_bits(bits);
            let expected = to_ord(want);
            assert_eq!(
                cmp_i128_f64(i, f),
                expected,
                "cmp_i128_f64({i}, {f} [{bits:#018x}])"
            );
            if let Ok(i64_v) = i64::try_from(i) {
                assert_eq!(
                    order_of(&V::Int64(i64_v), &V::Float64(f)),
                    expected,
                    "order_of(Int64({i64_v}), Float64({f}))"
                );
                assert_eq!(
                    order_of(&V::Float64(f), &V::Int64(i64_v)),
                    expected.reverse(),
                    "order_of(Float64({f}), Int64({i64_v}))"
                );
            } else if let Ok(u64_v) = u64::try_from(i) {
                assert_eq!(
                    order_of(&V::UInt64(u64_v), &V::Float64(f)),
                    expected,
                    "order_of(UInt64({u64_v}), Float64({f}))"
                );
            }
        }

        for &(dec_str, i, want) in super::order_golden::DECIMAL_VS_INT {
            let expected = to_ord(want);
            let parsed = DecimalRef::parse(dec_str)
                .map(DecimalRef::into_owned)
                .unwrap_or_else(|| panic!("golden decimal must parse: {dec_str}"));
            assert_eq!(
                cmp_decimal(&parsed, &decimal_from_i128(i)),
                expected,
                "cmp_decimal({dec_str}, {i})"
            );
            if let Ok(i64_v) = i64::try_from(i) {
                assert_eq!(
                    order_of(&V::Decimal(dec_str.into()), &V::Int64(i64_v)),
                    expected,
                    "order_of(Decimal({dec_str}), Int64({i64_v}))"
                );
            }
        }

        for &(a, b, want) in super::order_golden::DECIMAL_PAIRS {
            let expected = to_ord(want);
            assert_eq!(
                order_of(&V::Decimal(a.into()), &V::Decimal(b.into())),
                expected,
                "order_of(Decimal({a}), Decimal({b}))"
            );
            assert_eq!(
                order_of(&V::Decimal(b.into()), &V::Decimal(a.into())),
                expected.reverse(),
                "antisymmetry on ({b}, {a})"
            );
        }
    }
}

#[cfg(test)]
#[path = "value_order_golden.rs"]
mod order_golden;
