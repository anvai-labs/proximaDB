//! PostgreSQL's NUMERIC as constant folding needs it: a value and the number of
//! fraction digits it is displayed with. `10 / 1.0` is `10.0000000000000000`,
//! `1e1 * 1.0` is `10.0`: the scale is part of the value, so every operation
//! gives its result one, and a quotient is rounded to it.

use std::cmp::Ordering;

/// `coeff / 10^scale`, `scale` digits displayed after the point. An operation
/// whose result does not fit answers `None`: it is not folded, never rounded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PgNumeric {
    coeff: i128,
    scale: u32,
}

/// The most fraction digits PostgreSQL gives a quotient
/// (`NUMERIC_MAX_DISPLAY_SCALE`).
const MAX_DISPLAY_SCALE: u32 = 1_000;

/// The most fraction digits a NUMERIC holds; past it nothing is folded, so a
/// hostile exponent (`1e-999999999`) writes no text of its length.
const MAX_SCALE: u32 = 16_383;

fn pow10(digits: u32) -> Option<i128> {
    10_i128.checked_pow(digits)
}

impl PgNumeric {
    /// A NUMERIC constant, white space around it skipped; its scale is that of
    /// its fraction less its exponent (`1.50` two, `1.5e1` none).
    pub(crate) fn parse(text: &str) -> Option<Self> {
        let (negative, integer, fraction, exponent) =
            crate::services::dml::DmlService::decimal_token(crate::services::dml::pg_trim_space(
                text,
            ))?;
        let digits: i128 = format!("{integer}{fraction}").parse().ok()?;
        let digits = if negative { -digits } else { digits };
        let scale = i64::try_from(fraction.len()).ok()?.checked_sub(exponent)?;
        if digits == 0 && scale < 0 {
            return Some(Self::from(0));
        }
        Some(match u32::try_from(scale) {
            Ok(scale) if scale > MAX_SCALE => return None,
            Ok(scale) => Self {
                coeff: digits,
                scale,
            },
            Err(_) => Self {
                coeff: digits.checked_mul(pow10(u32::try_from(scale.checked_neg()?).ok()?)?)?,
                scale: 0,
            },
        })
    }

    pub(crate) fn is_zero(self) -> bool {
        self.coeff == 0
    }

    pub(crate) fn negated(self) -> Option<Self> {
        Some(Self {
            coeff: self.coeff.checked_neg()?,
            ..self
        })
    }

    /// Both coefficients at the larger of the two scales.
    fn aligned(self, other: Self) -> Option<(i128, i128, u32)> {
        let scale = self.scale.max(other.scale);
        let at = |value: Self| value.coeff.checked_mul(pow10(scale - value.scale)?);
        Some((at(self)?, at(other)?, scale))
    }

    pub(crate) fn compare(self, other: Self) -> Option<Ordering> {
        self.aligned(other).map(|(left, right, _)| left.cmp(&right))
    }

    pub(crate) fn add(self, other: Self) -> Option<Self> {
        let (left, right, scale) = self.aligned(other)?;
        let coeff = left.checked_add(right)?;
        Some(Self { coeff, scale })
    }

    pub(crate) fn sub(self, other: Self) -> Option<Self> {
        self.add(other.negated()?)
    }

    pub(crate) fn mul(self, other: Self) -> Option<Self> {
        Some(Self {
            coeff: self.coeff.checked_mul(other.coeff)?,
            scale: Some(self.scale + other.scale).filter(|scale| *scale <= MAX_SCALE)?,
        })
    }

    /// The remainder of the quotient truncated toward zero, at the larger of
    /// the two scales (`-7.5 % 2` is `-1.5`). `None` for a zero divisor.
    pub(crate) fn rem(self, other: Self) -> Option<Self> {
        let (left, right, scale) = self.aligned(other)?;
        if right == 0 {
            return None;
        }
        // `MIN % -1` is 0 where the quotient would not fit.
        let coeff = left.checked_rem(right).unwrap_or(0);
        Some(Self { coeff, scale })
    }

    /// The quotient rounded half away from zero at the scale PostgreSQL gives
    /// it. `None` for a zero divisor.
    pub(crate) fn div(self, other: Self) -> Option<Self> {
        let scale = self.quotient_scale(other);
        let mut divisor = other.coeff.unsigned_abs();
        let mut digits = scale + other.scale;
        if let Some(fewer) = digits.checked_sub(self.scale) {
            digits = fewer;
        } else {
            // The dividend has more digits than the quotient keeps. A divisor
            // past u128 is more than twice any dividend: the quotient is 0.
            let dropped = 10_u128.checked_pow(self.scale - digits);
            let Some(larger) = dropped.and_then(|power| divisor.checked_mul(power)) else {
                return (divisor != 0).then_some(Self { coeff: 0, scale });
            };
            divisor = larger;
            digits = 0;
        }
        let mut quotient = self.coeff.unsigned_abs().checked_div(divisor)?;
        let mut rest = self.coeff.unsigned_abs() % divisor;
        for done in 0..digits {
            if rest == 0 {
                // Only zeros follow; a zero has no digits to move.
                if quotient != 0 {
                    quotient = quotient.checked_mul(10_u128.checked_pow(digits - done)?)?;
                }
                break;
            }
            // `rest * 10 / divisor` by addition: both are below 2^127, so a
            // sum of two fits where the product may not.
            let (mut digit, mut next) = (0, 0);
            for _ in 0..10 {
                next += rest;
                if next >= divisor {
                    next -= divisor;
                    digit += 1;
                }
            }
            rest = next;
            quotient = quotient.checked_mul(10)?.checked_add(digit)?;
        }
        if rest >= divisor - rest {
            quotient = quotient.checked_add(1)?;
        }
        let coeff = i128::try_from(quotient).ok()?;
        let negative = (self.coeff < 0) != (other.coeff < 0);
        Some(Self {
            coeff: if negative { -coeff } else { coeff },
            scale,
        })
    }

    /// `select_div_scale`: at least 16 significant digits, estimated from the
    /// leading base-10000 digits, no less than either operand's scale, and no
    /// more than 1000.
    fn quotient_scale(self, other: Self) -> u32 {
        let leading = |value: Self| {
            if value.coeff == 0 {
                return (0, 0);
            }
            let digits = value.coeff.unsigned_abs().to_string();
            let power = digits.len() as i32 - 1 - value.scale as i32;
            let first = digits
                .bytes()
                .chain(std::iter::repeat(b'0'))
                .take(power.rem_euclid(4) as usize + 1)
                .fold(0, |number, digit| number * 10 + i32::from(digit - b'0'));
            (power.div_euclid(4), first)
        };
        let (left_weight, left) = leading(self);
        let (right_weight, right) = leading(other);
        let weight = left_weight - right_weight - i32::from(left <= right);
        let significant = (16 - 4 * weight).max(0) as u32;
        significant
            .max(self.scale)
            .max(other.scale)
            .min(MAX_DISPLAY_SCALE)
    }
}

impl From<i64> for PgNumeric {
    fn from(value: i64) -> Self {
        Self {
            coeff: i128::from(value),
            scale: 0,
        }
    }
}

/// The text of PostgreSQL's output function: no exponent, every digit of the
/// scale, no sign on a zero.
impl std::fmt::Display for PgNumeric {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let scale = self.scale as usize;
        let digits = format!("{:0>1$}", self.coeff.unsigned_abs(), scale + 1);
        let (integer, fraction) = digits.split_at(digits.len() - scale);
        let sign = if self.coeff < 0 { "-" } else { "" };
        let point = if scale > 0 { "." } else { "" };
        write!(out, "{sign}{integer}{point}{fraction}")
    }
}

/// The digits a NUMERIC takes from a double: 15, all it is good for, without
/// the zeros after them.
pub(crate) fn float8_digits(value: f64) -> String {
    without_trailing_zeros(&format!("{value:.14e}"))
}

/// The digits a NUMERIC takes from a real: 6.
pub(crate) fn float4_digits(value: f32) -> String {
    without_trailing_zeros(&format!("{value:.5e}"))
}

/// `1.50000e2` as `1.5e2`.
fn without_trailing_zeros(scientific: &str) -> String {
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((scientific, "0"));
    let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
    format!("{mantissa}e{exponent}")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each expression's text on PostgreSQL 19.0 (`SELECT (…)::text`).
    #[test]
    fn arithmetic_answers_as_postgresql_does() {
        for (left, op, right, expected) in [
            ("1", "/", "3.0", "0.33333333333333333333"),
            ("2", "/", "3.0", "0.66666666666666666667"),
            ("2.5", "/", "1.5", "1.6666666666666667"),
            ("10", "/", "1.0", "10.0000000000000000"),
            ("1e1", "*", "1.0", "10.0"),
            ("1e3", "*", "0.1", "100.0"),
            ("-1", "/", "3", "-0.33333333333333333333"),
            ("1.50", "+", "1", "2.50"),
            ("5", "%", "2.0", "1.0"),
            ("-7.5", "%", "2", "-1.5"),
            ("1", "/", "0.001", "1000.0000000000000000"),
            ("0.00", "/", "3", "0.00000000000000000000"),
            ("10000", "/", "9999", "1.0001000100010001"),
            ("9999", "/", "10000", "0.99990000000000000000"),
            ("6.0", "/", "1.0", "6.0000000000000000"),
            ("10001", "-", "3", "9998"),
            ("0.00001234", "-", "12345.6789", "-12345.67888766"),
            ("20", "+", "9999", "10019"),
            ("1e-10", "+", "1e3", "1000.0000000001"),
            ("3.0", "/", "7.5", "0.40000000000000000000"),
            ("3.0", "-", "0.1", "2.9"),
            ("12345.6789", "+", "7.5", "12353.1789"),
            ("0.00001234", "-", "9999", "-9998.99998766"),
            ("0.1", "+", "10001", "10001.1"),
            ("9999", "/", "9999", "1.00000000000000000000"),
            ("3", "+", "0.1", "3.1"),
            ("12345.6789", "*", "99999999.99", "1234567889876.543211"),
            ("1.5", "*", "7.5", "11.25"),
            ("12345.6789", "/", "10", "1234.5678900000000000"),
            ("12345.6789", "*", "0.00001234", "0.152345677626"),
            ("10", "/", "9999", "0.00100010001000100010"),
            ("20", "%", "10", "0"),
            ("-1.50", "+", "3.0", "1.50"),
            ("10000", "/", "1e3", "10.0000000000000000"),
            ("1e20", "/", "12345.6789", "8100000073710000.6708"),
            ("0.00", "/", "6.0", "0.00000000000000000000"),
            ("9999", "/", "-7.5", "-1333.2000000000000000"),
            ("1.5", "*", "0.1", "0.15"),
            ("3.0", "/", "9999", "0.00030003000300030003"),
            ("1e-10", "/", "0.001", "0.000000100000000000000000"),
            ("0", "/", "-7.5", "0.00000000000000000000"),
            ("10000", "-", "3.0", "9997.0"),
            ("1e-10", "*", "7.5", "0.00000000075"),
            ("0.00", "*", "6.0", "0.000"),
            ("0.001", "+", "7.5", "7.501"),
            ("1e20", "%", "3.0", "1.0"),
            ("9999", "/", "123456789012", "0.000000080991900729153884"),
            ("6.0", "/", "-1.50", "-4.0000000000000000"),
            ("10000", "/", "0.001", "10000000.000000000000"),
            ("3.0", "-", "0.00001234", "2.99998766"),
            ("2.5", "-", "0.001", "2.499"),
            ("10001", "/", "9999", "1.0002000200020002"),
            ("1.5", "/", "-1.50", "-1.00000000000000000000"),
            ("1e20", "+", "20", "100000000000000000020"),
            ("-7.5", "*", "20", "-150.0"),
            ("10000", "/", "10", "1000.0000000000000000"),
            ("3", "/", "1e3", "0.00300000000000000000"),
            ("2.0", "/", "2.0", "1.00000000000000000000"),
            ("3.0", "/", "1e1", "0.30000000000000000000"),
            ("2.0", "/", "12345.6789", "0.00016200000147420001"),
            ("1.0", "/", "0.00001234", "81037.277147487844"),
            ("99999999.99", "/", "12345.6789", "8100.0000729000006634"),
            ("-1.50", "/", "7.5", "-0.20000000000000000000"),
            ("1e20", "/", "2.0", "50000000000000000000.0"),
        ] {
            let (a, b) = (PgNumeric::parse(left), PgNumeric::parse(right));
            let (a, b) = (a.expect(left), b.expect(right));
            let value = match op {
                "+" => a.add(b),
                "-" => a.sub(b),
                "*" => a.mul(b),
                "/" => a.div(b),
                _ => a.rem(b),
            };
            let text = value.map(|value| value.to_string());
            assert_eq!(text.as_deref(), Some(expected), "{left} {op} {right}");
        }
    }

    #[test]
    fn a_constant_keeps_its_scale_and_a_zero_divisor_has_no_quotient() {
        for (text, expected) in [
            (" 1.50 ", "1.50"),
            ("1.5e1", "15"),
            ("1e3", "1000"),
            ("-1e-3", "-0.001"),
            ("-0.00", "0.00"),
            ("0e200", "0"),
            (".5", "0.5"),
            ("5.", "5"),
        ] {
            let read = PgNumeric::parse(text).map(|value| value.to_string());
            assert_eq!(read.as_deref(), Some(expected), "{text}");
        }
        for text in ["", "x", "1e200", "1e-999999999", "NaN", "0x10"] {
            assert_eq!(PgNumeric::parse(text), None, "{text}");
        }
        let (one, zero) = (PgNumeric::from(1), PgNumeric::from(0));
        assert_eq!((one.div(zero), one.rem(zero)), (None, None));
        let tenth = PgNumeric::parse("0.10").expect("a number");
        let same = PgNumeric::parse("0.1").expect("a number");
        assert_eq!(tenth.compare(same), Some(Ordering::Equal));
    }

    /// A quotient has at most 1000 fraction digits, fewer than its operands
    /// may have, on PostgreSQL 19.0 too; and its zeros are not worked out one
    /// by one.
    #[test]
    fn a_quotient_has_at_most_a_thousand_fraction_digits() {
        let last = |digit: &str| format!("0.{}{digit}", "0".repeat(999));
        for (left, right, expected) in [
            ("1e-1001", "1", last("0")),
            ("4e-1001", "1", last("0")),
            ("5e-1001", "1", last("1")),
            ("-5e-1001", "1", format!("-{}", last("1"))),
            ("1e-1100", "3", last("0")),
            ("0", "1e-16383", last("0")),
            ("0", "3e-16383", last("0")),
        ] {
            let quotient = PgNumeric::parse(left)
                .zip(PgNumeric::parse(right))
                .and_then(|(left, right)| left.div(right));
            let text = quotient.map(|quotient| quotient.to_string());
            assert_eq!(text, Some(expected), "{left} / {right}");
        }
        let zero = PgNumeric::parse("0").expect("zero");
        assert!(
            PgNumeric::parse("1e-1001")
                .expect("a number")
                .div(zero)
                .is_none()
        );
    }
}
