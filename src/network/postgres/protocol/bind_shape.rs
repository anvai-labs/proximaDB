//! Validate the Bind counts before expanding formats or rendering values.
//! The prepared statement defines arity even for NULL or binary parameters.

use super::PgType;

/// Preserve SQLSTATE 22003 for a decimal integer outside its Bind type.
/// Leave malformed text to the normal input conversion (22P02). A parser
/// can report overflow before noticing an invalid trailing character.
pub(super) fn integer_overflow(ty: &PgType, value: &str) -> bool {
    use std::num::IntErrorKind;
    let text = value.trim_ascii();
    let result = match ty {
        PgType::Int2 => text.parse::<i16>().map(|_| ()),
        PgType::Int4 => text.parse::<i32>().map(|_| ()),
        PgType::Int8 => text.parse::<i64>().map(|_| ()),
        _ => return false,
    };
    result.is_err_and(|e| {
        matches!(
            e.kind(),
            IntErrorKind::PosOverflow | IntErrorKind::NegOverflow
        )
    }) && text
        .strip_prefix(['+', '-'])
        .unwrap_or(text)
        .bytes()
        .all(|b| b.is_ascii_digit())
}

/// Whether `ty` is one of the integer parameter types whose text is read by
/// an `*in` function that accepts nothing but a (white-space-trimmed)
/// integer.
pub(super) fn integer_param_type(ty: &PgType) -> bool {
    matches!(ty, PgType::Int2 | PgType::Int4 | PgType::Int8)
}

fn integer_type_name(ty: &PgType) -> &'static str {
    match ty {
        PgType::Int2 => "smallint",
        PgType::Int4 => "integer",
        _ => "bigint",
    }
}

/// The SQLSTATE and message PostgreSQL's integer input functions raise for
/// `text`, or `None` when it is accepted: the text is read as
/// [`pg_integer_input`] reads it — white space skipped, a sign, decimal or
/// `0x` / `0o` / `0b` digits an `_` may separate — and a value outside the
/// parameter's width is 22003 with the text quoted, anything else 22P02.
pub(super) fn integer_param_error(ty: &PgType, text: &str) -> Option<(String, String)> {
    use crate::services::dml::{IntegerInput, pg_integer_input};
    let type_name = integer_type_name(ty);
    let (min, max): (i64, i64) = match ty {
        PgType::Int2 => (i64::from(i16::MIN), i64::from(i16::MAX)),
        PgType::Int4 => (i64::from(i32::MIN), i64::from(i32::MAX)),
        _ => (i64::MIN, i64::MAX),
    };
    match pg_integer_input(text) {
        IntegerInput::Value(value) if (min..=max).contains(&value) => None,
        // A well-formed number the type cannot hold — whatever the magnitude.
        IntegerInput::Value(_) | IntegerInput::OutOfRange => Some((
            "22003".to_string(),
            format!("value \"{text}\" is out of range for type {type_name}"),
        )),
        IntegerInput::Invalid => Some((
            "22P02".to_string(),
            format!("invalid input syntax for type {type_name}: \"{text}\""),
        )),
    }
}

/// The value of `text` as the float input function of `ty` reads it
/// (`float8in`, `float4in`): `Ok(Some(value))` for a finite number or a hex
/// integer, `Ok(None)` for a non-finite spelling (`Infinity`, `-inf`, `NaN`,
/// in any case) — a value, never an error — and `Err((SQLSTATE, message))` as
/// PostgreSQL refuses the text: 22P02 `invalid input syntax for type …` for
/// anything that is not a number (`x`, `''`, `1_0`, `1e`), 22003 `"<text>" is
/// out of range for type …` for a value the width cannot hold (`1e400` into
/// double precision, `1e50` into real) and for a nonzero mantissa that
/// underflows to zero (`1e-400`; `0e-400` is 0) — for a real, the double's
/// own overflow or underflow too (`1e400` into real). Leading and trailing
/// white space is skipped; a sign may precede anything.
pub(super) fn pg_float_input(ty: &PgType, text: &str) -> Result<Option<f64>, (String, String)> {
    let (type_name, real) = match ty {
        PgType::Float4 => ("real", true),
        PgType::Float8 => ("double precision", false),
        _ => return Ok(Some(0.0)),
    };
    let invalid = || {
        (
            "22P02".to_string(),
            format!("invalid input syntax for type {type_name}: \"{text}\""),
        )
    };
    let out_of_range = || {
        (
            "22003".to_string(),
            format!("\"{text}\" is out of range for type {type_name}"),
        )
    };
    // PostgreSQL's input function skips ASCII white space only (as
    // `pg_trim_space` does): a no-break space is not white space to it.
    let token = crate::services::dml::pg_trim_space(text);
    if token.is_empty() {
        return Err(invalid());
    }
    let (negative, body) = match token.strip_prefix(['+', '-']) {
        Some(rest) => (token.starts_with('-'), rest),
        None => (false, token),
    };
    // One sign: Rust's float parse would read a second (`--5`).
    if body.starts_with(['+', '-']) {
        return Err(invalid());
    }
    let sign = if negative { -1.0 } else { 1.0 };
    let unsigned = body.to_ascii_lowercase();
    if unsigned == "inf" || unsigned == "infinity" || unsigned == "nan" {
        return Ok(None);
    }
    let mantissa_zero = |mantissa: &str| {
        mantissa
            .bytes()
            .all(|byte| !byte.is_ascii_digit() || byte == b'0')
    };
    // A hexadecimal float, as C99 and PostgreSQL's float input read it:
    // `0x` hex digits, an optional fraction, an optional binary exponent
    // (`0x1F` is 31, `0x1p3` is 8, `0x1.8p1` is 3).
    let value = if let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        let Some(magnitude) = hex_float(hex) else {
            return Err(invalid());
        };
        let magnitude = if real {
            f64::from(magnitude as f32)
        } else {
            magnitude
        };
        sign * magnitude
    } else if real {
        // Read once, in the width of the type, as `float4in` does. A double
        // narrowed afterwards rounds twice: `3.4028235677973366e38` lies just
        // below the midpoint past the largest real and is that real, but its
        // nearest double is the midpoint, which narrows to an infinity.
        let Ok(parsed) = body.parse::<f32>() else {
            return Err(invalid());
        };
        sign * f64::from(parsed)
    } else {
        // Rust's parse answers an infinity for `1e400` and a zero for `1e-400`
        // without an error: both are out of range for the width read.
        let Ok(parsed) = body.parse::<f64>() else {
            return Err(invalid());
        };
        sign * parsed
    };
    let underflows = value == 0.0
        && body
            .split(['e', 'E', 'p', 'P'])
            .next()
            .is_some_and(|m| !mantissa_zero(m) && !hex_zero(m));
    if value.is_infinite() || underflows {
        return Err(out_of_range());
    }
    Ok(Some(value))
}

/// The value of a hexadecimal float's digits after `0x`: hex digits with an
/// optional `.` fraction and an optional `p` binary exponent; `None` for
/// any other shape.
fn hex_float(hex: &str) -> Option<f64> {
    let (mantissa, exponent) = match hex.find(['p', 'P']) {
        Some(at) => (&hex[..at], Some(&hex[at + 1..])),
        None => (hex, None),
    };
    let negative_exponent = exponent.is_some_and(|exponent| exponent.starts_with('-'));
    // Digits after one optional sign; a `p` without them is no exponent. An
    // exponent past i32 is as far out of range as its limit.
    let exponent: i32 = match exponent {
        Some(exponent) => {
            let digits = exponent.strip_prefix(['+', '-']).unwrap_or(exponent);
            if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
                return None;
            }
            digits.parse().unwrap_or(i32::MAX)
        }
        None => 0,
    };
    let exponent = if negative_exponent {
        -exponent
    } else {
        exponent
    };
    let (integer_part, fraction_part) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    if (integer_part.is_empty() && fraction_part.is_empty())
        || !integer_part.bytes().all(|byte| byte.is_ascii_hexdigit())
        || !fraction_part.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return None;
    }
    let mut value = 0.0f64;
    for byte in integer_part.bytes().chain(fraction_part.bytes()) {
        value = value * 16.0 + f64::from(char::from(byte).to_digit(16)?);
    }
    // Each fraction digit is a sixteenth: four binary places.
    let exponent = exponent
        .saturating_sub(4 * i32::try_from(fraction_part.len()).ok()?)
        .clamp(-2040, 2040);
    // In two steps: `2^-1074` is the least double, and `powi` reaches it
    // through a reciprocal that is already infinite.
    let half = exponent / 2;
    Some(value * 2f64.powi(half) * 2f64.powi(exponent - half))
}

/// Whether a hex-float mantissa is all zeros (`0x0p3`, `0x0.0`).
fn hex_zero(mantissa: &str) -> bool {
    mantissa
        .bytes()
        .all(|byte| !byte.is_ascii_hexdigit() || byte == b'0')
}

/// The SQLSTATE and message PostgreSQL's float input functions raise for
/// `text` of a float-typed parameter, or `None` when it is accepted
/// ([`pg_float_input`]).
pub(super) fn float_param_error(ty: &PgType, text: &str) -> Option<(String, String)> {
    pg_float_input(ty, text).err()
}

/// A PostgreSQL receive function that could not consume its fixed-width
/// value reports a protocol violation. Leftover bytes after a valid value
/// are an invalid binary representation. Variable-length types have their
/// own decoders. Never apply binary widths to text or NULL values.
pub(super) fn binary_width(ty: &PgType, length: usize) -> Result<(), (&'static str, &'static str)> {
    let Ok(required) = usize::try_from(ty.size()) else {
        return Ok(());
    };
    match length.cmp(&required) {
        std::cmp::Ordering::Less => Err(("08P01", "insufficient data left in message")),
        std::cmp::Ordering::Greater => {
            Err(("22P03", "incorrect binary data format in bind parameter"))
        }
        std::cmp::Ordering::Equal => Ok(()),
    }
}

pub(crate) fn validate(
    expected: usize,
    supplied: usize,
    formats: &[i16],
    trailing: usize,
) -> Result<(), (&'static str, &'static str)> {
    if supplied != expected {
        return Err((
            "08P01",
            "Bind parameter count does not match the prepared statement",
        ));
    }
    if formats.len() > 1 && formats.len() != supplied {
        return Err(("08P01", "Bind needs zero, one or one format per parameter"));
    }
    if trailing != 0 {
        return Err(("08P01", "unexpected trailing bytes in Bind"));
    }
    if formats.iter().any(|code| !matches!(code, 0 | 1)) {
        return Err((
            "22023",
            "parameter format code must be 0 (text) or 1 (binary)",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{PgType, binary_width, validate};

    #[test]
    fn valid_decimal_syntax_can_still_be_outside_the_declared_integer_type() {
        use super::integer_overflow;
        for (ty, min, max, low, high) in [
            (PgType::Int2, "-32768", "32767", "-32769", "32768"),
            (
                PgType::Int4,
                "-2147483648",
                "2147483647",
                "-2147483649",
                "2147483648",
            ),
            (
                PgType::Int8,
                "-9223372036854775808",
                "9223372036854775807",
                "-9223372036854775809",
                "9223372036854775808",
            ),
        ] {
            for valid in [min, max, "0"] {
                assert!(!integer_overflow(&ty, valid));
            }
            for value in [low, high, &format!(" +{high}  ")] {
                assert!(integer_overflow(&ty, value));
                assert!(!integer_overflow(&PgType::Text, value));
            }
            assert!(!integer_overflow(&ty, &format!("{high}x")));
        }
    }

    /// A float-typed parameter's text is read by its input function at Bind,
    /// as PostgreSQL's `float8in` / `float4in` read it: white space skipped,
    /// a sign, the non-finite spellings and a hex integer accepted; a value
    /// the width cannot hold and a nonzero mantissa that underflows to zero
    /// are 22003 with the text quoted; anything else 22P02.
    #[test]
    fn float_parameter_text_is_read_as_postgresql_reads_it() {
        use super::{float_param_error, pg_float_input};
        for (ty, type_name, accepted, out_of_range, invalid) in [
            (
                PgType::Float8,
                "double precision",
                &[
                    "1.5",
                    " 1.5 ",
                    "\t1.5\n",
                    "+1.5",
                    "1.",
                    ".5",
                    "1e3",
                    "2.5e0",
                    "0x10",
                    "-0x1F",
                    "0x1FFFFFFFFFFFFFFFF",
                    "Infinity",
                    "-inf",
                    "NaN",
                    "nan",
                    "1e308",
                    "1e-323",
                    "0e-400",
                    "0.0e400",
                ][..],
                &["1e400", "1e309", "-1e400", "1e-400", "1.0e-400", "1e-324"][..],
                &[
                    "x",
                    "",
                    "1_0",
                    "0b101",
                    "0o17",
                    "0x",
                    "1e",
                    "-",
                    "1,5",
                    "1.5x",
                    "1e1_0",
                    "2.5\u{a0}",
                    "\u{a0}2.5",
                    "2.5\u{2028}",
                ][..],
            ),
            (
                PgType::Float4,
                "real",
                &[
                    "1.5",
                    "1e38",
                    "3.4e38",
                    "3.4028235e38",
                    "1e-45",
                    "7.1e-46",
                    "0e-46",
                    "Infinity",
                    "NaN",
                    "0x10",
                ][..],
                &[
                    "1e50",
                    "1e-50",
                    "1e300",
                    "3.5e38",
                    "3.4028236e38",
                    "1e-46",
                    "7e-46",
                    "1e400",
                    "-1e400",
                    "1e-400",
                ][..],
                &["x", "", "1_0"][..],
            ),
        ] {
            for text in accepted {
                assert_eq!(float_param_error(&ty, text), None, "{ty:?} {text:?}");
            }
            for text in out_of_range {
                assert_eq!(
                    float_param_error(&ty, text),
                    Some((
                        "22003".to_string(),
                        format!("\"{text}\" is out of range for type {type_name}")
                    )),
                    "{ty:?} {text:?}"
                );
            }
            for text in invalid {
                assert_eq!(
                    float_param_error(&ty, text),
                    Some((
                        "22P02".to_string(),
                        format!("invalid input syntax for type {type_name}: \"{text}\"")
                    )),
                    "{ty:?} {text:?}"
                );
            }
        }
        // The value the input function read: written as the number, never as
        // the text the driver spelled it with.
        assert_eq!(pg_float_input(&PgType::Float8, " 1.5 "), Ok(Some(1.5)));
        assert_eq!(pg_float_input(&PgType::Float8, "0x10"), Ok(Some(16.0)));
        for (text, value) in [
            ("0x1F", 31.0),
            ("0x1p3", 8.0),
            ("0x1.8p1", 3.0),
            ("0X1P-2", 0.25),
            ("-0x10", -16.0),
            ("0x0p3", 0.0),
            ("0x1FFFFFFFFFFFFFFFF", 3.689_348_814_741_910_3e19),
        ] {
            assert_eq!(
                pg_float_input(&PgType::Float8, text),
                Ok(Some(value)),
                "{text}"
            );
        }
        for text in ["0x", "0x1p", "0x1p+", "0x1_0", "0xg", "0x1.2.3"] {
            assert!(float_param_error(&PgType::Float8, text).is_some(), "{text}");
        }
        assert_eq!(pg_float_input(&PgType::Float8, "2.5e0"), Ok(Some(2.5)));
        assert_eq!(pg_float_input(&PgType::Float8, "Infinity"), Ok(None));
        assert_eq!(pg_float_input(&PgType::Float8, "-NaN"), Ok(None));
        assert_eq!(
            pg_float_input(&PgType::Float4, "7.1e-46"),
            Ok(Some(f64::from(f32::from_bits(1))))
        );
        // The limits of a real, read in one rounding (PostgreSQL 19).
        for (text, value) in [
            ("3.4028235677973366e38", Some(f32::MAX)),
            ("-3.4028235677973366e38", Some(f32::MIN)),
            ("3.40282357e38", None),
            ("7.006492321624086e-46", Some(f32::from_bits(1))),
            ("7.006492321624085e-46", None),
        ] {
            assert_eq!(
                pg_float_input(&PgType::Float4, text).ok(),
                value.map(|value| Some(f64::from(value))),
                "{text}"
            );
        }
        // Another type is not read here.
        assert_eq!(float_param_error(&PgType::Int4, "x"), None);
    }

    /// PostgreSQL's integer input functions read `1_000`, `0x1F`, `0o17` and
    /// `0b101` as 1000, 31, 15 and 5 — an `_` between digits, or right after
    /// the radix prefix — refuse `1_`, `_1`, `1__000`, `0x`, `2.5` as 22P02,
    /// and report a well-formed number past the width as 22003 with the text
    /// quoted.
    #[test]
    fn integer_parameter_text_is_read_as_postgresql_reads_it() {
        use super::integer_param_error;
        for (ty, type_name, accepted, past_width, invalid) in [
            (
                PgType::Int2,
                "smallint",
                &[
                    "1_000",
                    "0x7fff",
                    "0o_77_777",
                    "0b1_1",
                    " +7 ",
                    "-0x8000",
                    "0x_7f_ff",
                ][..],
                &[
                    "32768",
                    "0x8000",
                    "0x_8000_0000",
                    "-32769",
                    "99999999999999999999",
                ][..],
                &["_1", "1_", "1__0", "0x", "32768.0", "x", "0x_"][..],
            ),
            (
                PgType::Int4,
                "integer",
                &[
                    "1_000",
                    "0x1F",
                    "0b101",
                    "1_0",
                    "0x_7fff_ffff",
                    "-0x8000_0000",
                ][..],
                &[
                    "2147483648",
                    "0x80000000",
                    "-2147483649",
                    "99999999999999999999",
                ][..],
                &["2.5", "1e3", "1__000", "-_1", "0x1p3"][..],
            ),
            (
                PgType::Int8,
                "bigint",
                &[
                    "9_223_372_036_854_775_807",
                    "0x1_0000_0000",
                    "-0x8000000000000000",
                    "0b1111_1111",
                ][..],
                &[
                    "9223372036854775808",
                    "0xffffffffffffffff",
                    "0x1_0000_0000_0000_0000",
                ][..],
                &["1_000.5", "0b1111_", "1__0", "0O1_0o"][..],
            ),
        ] {
            for text in accepted {
                assert_eq!(integer_param_error(&ty, text), None, "{ty:?} {text:?}");
            }
            for text in past_width {
                let expected = format!("value \"{text}\" is out of range for type {type_name}");
                assert_eq!(
                    integer_param_error(&ty, text)
                        .as_ref()
                        .map(|(code, message)| (code.as_str(), message.as_str())),
                    Some(("22003", expected.as_str())),
                    "{ty:?} {text:?}"
                );
            }
            for text in invalid {
                let expected = format!("invalid input syntax for type {type_name}: \"{text}\"");
                assert_eq!(
                    integer_param_error(&ty, text)
                        .as_ref()
                        .map(|(code, message)| (code.as_str(), message.as_str())),
                    Some(("22P02", expected.as_str())),
                    "{ty:?} {text:?}"
                );
            }
        }
    }

    #[test]
    fn receive_underflow_and_leftover_bytes_have_different_sqlstates() {
        for ty in [
            PgType::Bool,
            PgType::Int2,
            PgType::Int4,
            PgType::Int8,
            PgType::Float4,
            PgType::Float8,
            PgType::Date,
            PgType::Timestamp,
            PgType::Uuid,
        ] {
            let n = ty.size() as usize;
            assert_eq!(binary_width(&ty, n - 1).unwrap_err().0, "08P01");
            assert!(binary_width(&ty, n).is_ok());
            assert_eq!(binary_width(&ty, n + 1).unwrap_err().0, "22P03");
        }
        for ty in [
            PgType::Text,
            PgType::Varchar,
            PgType::Numeric,
            PgType::Vector,
        ] {
            assert!(binary_width(&ty, 0).is_ok());
        }
    }

    #[test]
    fn zero_single_and_per_parameter_formats_share_the_parse_arity() {
        for (count, formats) in [(0, &[][..]), (2, &[]), (2, &[1]), (2, &[0, 1])] {
            assert_eq!(validate(count, count, formats, 0), Ok(()));
        }
        for (expected, got, formats, trailing) in [
            (2, 1, &[][..], 0),
            (1, 2, &[0], 0),
            (0, 1, &[1], 0),
            (3, 3, &[1, 1], 0),
            (1, 1, &[1, 1], 0),
            (1, 1, &[], 1),
        ] {
            assert_eq!(
                validate(expected, got, formats, trailing).unwrap_err().0,
                "08P01"
            );
        }
        for code in [-1, 2, 256] {
            assert_eq!(validate(1, 1, &[code], 0).unwrap_err().0, "22023");
        }
    }
}
