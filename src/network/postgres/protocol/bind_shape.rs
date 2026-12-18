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
/// `text`, or `None` when it is accepted: surrounding white space skipped, an
/// optional sign and digits only; a value outside the parameter's width is
/// 22003, anything else 22P02.
pub(super) fn integer_param_error(ty: &PgType, text: &str) -> Option<(String, String)> {
    let type_name = integer_type_name(ty);
    let parsed: std::result::Result<i64, _> = text
        .trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r' | '\u{000B}' | '\u{000C}'))
        .parse();
    match parsed {
        Ok(value) => {
            let in_range = match ty {
                PgType::Int2 => i16::try_from(value).is_ok(),
                PgType::Int4 => i32::try_from(value).is_ok(),
                _ => true,
            };
            if in_range {
                None
            } else {
                Some(("22003".to_string(), format!("{type_name} out of range")))
            }
        }
        // `int4in` reports a number it cannot hold — whatever the magnitude —
        // as out of range, and only non-numeric text as invalid input.
        Err(error)
            if matches!(
                error.kind(),
                std::num::IntErrorKind::PosOverflow | std::num::IntErrorKind::NegOverflow
            ) =>
        {
            Some(("22003".to_string(), format!("{type_name} out of range")))
        }
        Err(_) => Some((
            "22P02".to_string(),
            format!("invalid input syntax for type {type_name}: \"{}\"", text),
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
