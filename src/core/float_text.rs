//! The text PostgreSQL's float output functions give a value.

/// `float8out`: the shortest digits that read back as `value`, with an
/// exponent below 1e-4 and from 1e15.
pub(crate) fn float8_text(value: f64) -> String {
    let digits = shortest_inside(
        format!("{value:e}"),
        (2_f64.powi(52)..1e41).contains(&value.abs()),
        |precision| format!("{value:.precision$e}"),
        |text| text.parse() == Ok(value),
    );
    text(&digits, 15)
}

/// `float4out`: as [`float8_text`], with an exponent from 1e6.
pub(crate) fn float4_text(value: f32) -> String {
    let digits = shortest_inside(
        format!("{value:e}"),
        (2_f32.powi(22)..1e21).contains(&value.abs()),
        |precision| format!("{value:.precision$e}"),
        |text| text.parse() == Ok(value),
    );
    text(&digits, 6)
}

/// The shortest digits PostgreSQL writes. They are Rust's `shortest` but for
/// two ties. Where two texts of that length are equally near to the value,
/// PostgreSQL takes the even one (`-9.155227661132812`). And digits exactly
/// halfway to the next float, which read back only because a tie goes to the
/// even float, are not used: more are written (`71582430319392064`, whose
/// shortest ends in `60`). `at` writes the value, rounded half to even, with so
/// many fraction digits.
///
/// `may_be_halfway` is false for a value no text this short is halfway beside,
/// which spares nearly every value the slow check. A halfway point is an odd
/// number of 54 bits (25 for a real) times a power of two. Below a half it is
/// longer than 17 digits (below a quarter than 9), and times 5 to the 24th (12th) it is no such
/// number: so the value is from 2^52 to 1e41 (2^22 to 1e21).
fn shortest_inside(
    shortest: String,
    may_be_halfway: bool,
    at: impl Fn(usize) -> String,
    reads_back: impl Fn(&str) -> bool,
) -> String {
    let mantissa = shortest.split('e').next().unwrap_or_default();
    let fraction = mantissa.split('.').nth(1).map_or(0, str::len);
    if !may_be_halfway {
        return Some(at(fraction))
            .filter(|text| reads_back(text))
            .unwrap_or(shortest);
    }
    let Some(inside) = is_inside(&shortest, &reads_back) else {
        return shortest;
    };
    let last = if inside { fraction } else { 17 };
    (fraction..=last)
        .map(at)
        .find(|text| is_inside(text, &reads_back) == Some(true))
        .unwrap_or(shortest)
}

/// Whether `scientific` still reads back when moved by the least amount to
/// either side, so is not at the end of the range that rounds to the value.
/// `None` for a zero and for what is not digits (`inf`).
fn is_inside(scientific: &str, reads_back: impl Fn(&str) -> bool) -> Option<bool> {
    let (mantissa, exponent) = scientific.split_once('e')?;
    let fraction = mantissa
        .split_once('.')
        .map_or(0, |(_, digits)| digits.len());
    let digits: u64 = mantissa.replace(['.', '-'], "").parse().ok()?;
    let below = digits.checked_sub(1)?;
    // Sixty more digits: less than any decimal of this length, not itself
    // halfway, is away from the halfway point.
    let exponent = exponent.parse::<i64>().ok()? - i64::try_from(fraction).ok()? - 60;
    let sign = if mantissa.starts_with('-') { "-" } else { "" };
    Some(
        reads_back(&format!("{sign}{digits}{:060}e{exponent}", 1))
            && reads_back(&format!("{sign}{below}{}e{exponent}", "9".repeat(60))),
    )
}

/// Rust's `1.5e-7` as PostgreSQL spells it: without an exponent from 1e-4 to
/// below `1e{plain_below}`, else with one of at least two digits.
fn text(scientific: &str, plain_below: i32) -> String {
    let (sign, unsigned) = match scientific.strip_prefix('-') {
        Some(unsigned) => ("-", unsigned),
        None => ("", scientific),
    };
    let Some((mantissa, Ok(exponent))) = unsigned
        .split_once('e')
        .map(|(mantissa, exponent)| (mantissa, exponent.parse::<i32>()))
    else {
        let word = if unsigned == "inf" {
            "Infinity"
        } else {
            unsigned
        };
        return format!("{sign}{word}");
    };
    if !(-4..plain_below).contains(&exponent) {
        let direction = if exponent < 0 { '-' } else { '+' };
        return format!("{sign}{mantissa}e{direction}{:02}", exponent.abs());
    }
    let digits = mantissa.replace('.', "");
    let Ok(point) = usize::try_from(exponent + 1) else {
        let zeros = "0".repeat(exponent.unsigned_abs() as usize - 1);
        return format!("{sign}0.{zeros}{digits}");
    };
    if point == 0 {
        format!("{sign}0.{digits}")
    } else if digits.len() <= point {
        format!("{sign}{digits:0<point$}")
    } else {
        format!("{sign}{}.{}", &digits[..point], &digits[point..])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every text is PostgreSQL 19.0's (`SELECT <value>::float8::text`).
    #[test]
    fn floats_print_as_postgresql_prints_them() {
        for (value, expected) in [
            (0.0, "0"),
            (-0.0, "-0"),
            (0.1, "0.1"),
            (-2.5, "-2.5"),
            (0.0001, "0.0001"),
            (0.00001234, "1.234e-05"),
            (123_456_789_012_345.0, "123456789012345"),
            (1e15, "1e+15"),
            (123_456_789_012_345_680.0, "1.2345678901234568e+17"),
            (-1e308, "-1e+308"),
            (71_582_430_319_392_064.0, "7.1582430319392064e+16"),
            (-9.1552276611328125, "-9.155227661132812"),
            (900_719_925_474_099.25, "900719925474099.2"),
            (0.00123, "0.00123"),
            (120.0, "120"),
            (-71_582_430_319_392_064.0, "-7.1582430319392064e+16"),
            (422_370_501_573_591_168.0, "4.2237050157359117e+17"),
            (15_132_835_678_806_442.0, "1.5132835678806442e+16"),
            (33_875_958_830_034_416.0, "3.3875958830034416e+16"),
            (427_085_919_835_599_232.0, "4.2708591983559923e+17"),
            (5e-324, "5e-324"),
            (f64::INFINITY, "Infinity"),
            (f64::NEG_INFINITY, "-Infinity"),
            (f64::NAN, "NaN"),
        ] {
            assert_eq!(float8_text(value), expected);
        }
        for (value, expected) in [
            (0.1_f32, "0.1"),
            (123_456.0, "123456"),
            (1e6, "1e+06"),
            (16_777_216.0, "1.6777216e+07"),
            (1e-5, "1e-05"),
            (1_314_375_936.0, "1.3143759e+09"),
            (371_910_016.0, "3.7191002e+08"),
            (5_645_087_744.0, "5.6450877e+09"),
            (2_058_264_064.0, "2.0582641e+09"),
            (f32::NEG_INFINITY, "-Infinity"),
        ] {
            assert_eq!(float4_text(value), expected);
        }
    }
}
