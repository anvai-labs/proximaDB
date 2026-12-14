//! Validate the Bind counts before expanding formats or rendering values.
//! The prepared statement defines arity even for NULL or binary parameters.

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
    use super::validate;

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
