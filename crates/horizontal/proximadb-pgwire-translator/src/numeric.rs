//! Finite NUMERIC transport for Arrow Decimal128. PostgreSQL's wire
//! groups have four decimal digits each and a signed base-10000 weight.
//! Keep the declared fractional width, including trailing zeros.

use std::fmt::Write;

const NEG: u16 = 0x4000;
const PRECISION: usize = 38;

fn parts(text: &str) -> Result<(bool, &str, &str), String> {
    let text = text.trim();
    let unsigned = text.strip_prefix(['-', '+']).unwrap_or(text);
    let (whole, frac) = unsigned.split_once('.').unwrap_or((unsigned, ""));
    if (whole.is_empty() && frac.is_empty())
        || !whole
            .bytes()
            .chain(frac.bytes())
            .all(|v| v.is_ascii_digit())
    {
        return Err("expected a finite, fixed-point numeric".into());
    }
    let whole = whole.trim_start_matches('0');
    if whole.len().saturating_add(frac.len()) > PRECISION {
        return Err("numeric exceeds Decimal128 precision".into());
    }
    Ok((text.starts_with('-'), whole, frac))
}

/// SQL precision and scale for an exact, finite parameter. Only these
/// integers go into the cast target. The value is bound as a literal.
pub fn precision_scale(text: &str) -> Result<(usize, usize), String> {
    let (_, whole, frac) = parts(text)?;
    Ok(((whole.len() + frac.len()).max(1), frac.len()))
}

/// Write a finite numeric_send payload. Strip redundant base-10000
/// groups at both ends but never change the display scale.
pub fn encode(text: &str) -> Result<Vec<u8>, String> {
    let (negative, whole, frac) = parts(text)?;
    let left = whole.len().div_ceil(4);
    let right = frac.len().div_ceil(4);
    let digits = std::iter::repeat_n(b'0', left * 4 - whole.len())
        .chain(whole.bytes())
        .chain(frac.bytes())
        .chain(std::iter::repeat_n(b'0', right * 4 - frac.len()));
    let mut groups = vec![0u16; left + right];
    for (i, digit) in digits.enumerate() {
        groups[i / 4] = groups[i / 4] * 10 + u16::from(digit - b'0');
    }
    let mut weight = 0i16;
    let mut sign = 0;
    let significant = if let (Some(first), Some(last)) = (
        groups.iter().position(|v| *v != 0),
        groups.iter().rposition(|v| *v != 0),
    ) {
        weight = left as i16 - first as i16 - 1;
        if negative {
            sign = NEG;
        }
        &groups[first..=last]
    } else {
        &[]
    };
    Ok([
        significant.len() as u16,
        weight as u16,
        sign,
        frac.len() as u16,
    ]
    .into_iter()
    .chain(significant.iter().copied())
    .flat_map(u16::to_be_bytes)
    .collect())
}

/// Decode an exact parameter, checking all lengths before allocating.
/// Reject significant digits beyond the claimed dscale instead of
/// changing equality, comparison or grouping through silent rounding.
pub fn decode(bytes: &[u8]) -> Result<String, String> {
    if bytes.len() < 8 {
        return Err("numeric header is truncated".into());
    }
    let word = |i: usize| u16::from_be_bytes([bytes[i], bytes[i + 1]]);
    let count = usize::from(word(0));
    let weight = i32::from(word(2) as i16);
    let sign = word(4);
    let scale = usize::from(word(6));
    if bytes.len() != 8 + count * 2
        || count > 11
        || !matches!(sign, 0 | NEG)
        || scale > PRECISION
        || !(-10..=9).contains(&weight)
    {
        return Err("invalid or unsupported numeric header".into());
    }
    let right = scale.div_ceil(4);
    let left = (weight + 1).max(1) as usize;
    let mut groups = vec![0u16; left + right];
    for i in 0..count {
        let group = word(8 + 2 * i);
        let idx = (left as i32 - 1 - weight) as usize + i;
        if group >= 10_000 || idx >= groups.len() {
            return Err("numeric group outside precision or scale".into());
        }
        groups[idx] = group;
    }
    let mut digits = String::with_capacity(groups.len() * 4);
    for group in groups {
        write!(&mut digits, "{group:04}").map_err(|e| e.to_string())?;
    }
    let (whole, frac) = digits.split_at(4 * left);
    if frac[scale..].bytes().any(|d| d != b'0') {
        return Err("numeric scale would truncate significant digits".into());
    }
    let whole = whole.trim_start_matches('0');
    let mut out = String::new();
    if sign == NEG && digits.bytes().any(|d| d != b'0') {
        out.push('-');
    }
    out.push_str(if whole.is_empty() { "0" } else { whole });
    if scale > 0 {
        out.push('.');
        out.push_str(&frac[..scale]);
    }
    precision_scale(&out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    // PostgreSQL 19 SELECT encode(numeric_send(v),'hex') at each original dscale.
    #[test]
    fn finite_round_trips_match_numeric_send() {
        for (text, hex) in [
            ("-12.3400", "0002000040000004000c0d48"),
            ("0.005670000", "0002ffff0000000900381b58"),
            ("0.00000000001", "0001fffd0000000b000a"),
            ("0.00000", "0000000000000005"),
            ("100000000", "00010002000000000001"),
            (
                "99999999999999999999999999999999999999",
                "000a0009000000000063270f270f270f270f270f270f270f270f270f",
            ),
            ("1.6666666666666667", "000500000000001000011a0a1a0a1a0a1a0b"),
        ] {
            let bytes = encode(text).unwrap();
            let expected = (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect::<Vec<_>>();
            assert_eq!(bytes, expected, "{text}");
            assert_eq!(decode(&bytes).unwrap(), text);
        }
        assert_eq!(decode(&encode(" -0.00 ").unwrap()).unwrap(), "0.00");
        assert_eq!(decode(&encode("+.125").unwrap()).unwrap(), "0.125");
        assert_eq!(
            decode(&encode("123456789012345678901234567890123.45678").unwrap()).unwrap(),
            "123456789012345678901234567890123.45678"
        );
    }

    #[test]
    fn refuses_non_finite_oversize_truncated_and_lossy_values() {
        for s in [
            "",
            "-",
            ".",
            "NaN",
            "Infinity",
            "1.03x",
            "0.0.0",
            "1e-3",
            "٣",
            "123456789012345678901234567890123456789",
        ] {
            assert!(encode(s).is_err(), "{s}");
        }
        let ok = encode("123.45").unwrap();
        for n in 0..ok.len() {
            assert!(decode(&ok[..n]).is_err());
        }
        for (offset, value) in [
            (0, 65535),
            (2, 32767),
            (2, 32768),
            (4, 49152),
            (6, 39),
            (6, 1),
            (8, 10000),
        ] {
            let mut bad = ok.clone();
            bad[offset..offset + 2].copy_from_slice(&(value as u16).to_be_bytes());
            assert!(decode(&bad).is_err(), "{bad:?}");
        }
        let mut bad = ok;
        bad.push(0);
        assert!(decode(&bad).is_err());
    }
}
