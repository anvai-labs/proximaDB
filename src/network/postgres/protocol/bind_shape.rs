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
