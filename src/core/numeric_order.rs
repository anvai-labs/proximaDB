//! Shared ordering for PostgreSQL-compatible numeric predicates and sort keys.

/// A decimal as its text writes it. Nothing is copied: the significant
/// digits are positions in the text, so a decimal against another decimal
/// is compared without an allocation.
#[derive(Clone, Copy)]
pub(crate) enum DecimalRef<'a> {
    NegInf,
    Zero,
    PosInf,
    Nan,
    Finite {
        negative: bool,
        /// The digits before and after the dot; every character is `0` to `9`.
        whole: &'a str,
        fraction: &'a str,
        /// Where the significant digits start in `whole` followed by `fraction`,
        /// and how many there are: no leading or trailing zero, at least one.
        first: usize,
        len: usize,
        /// The value is `(-1)^negative * 0.d_0 d_1 ... * 10^exp10`.
        exp10: i64,
    },
}

/// Two floats as PostgreSQL orders them: a NaN is greater than every other
/// value and equal to another NaN; a positive and a negative zero are equal.
pub(crate) fn float_order(x: f64, y: f64) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match (x.is_nan(), y.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        // Neither operand is NaN, so IEEE ordering is total (and +0.0 == -0.0).
        (false, false) => x.partial_cmp(&y).unwrap_or(Ordering::Equal),
    }
}

impl<'a> DecimalRef<'a> {
    pub(crate) fn is_finite(self) -> bool {
        matches!(self, Self::Zero | Self::Finite { .. })
    }

    /// The decimal a text writes, or `None` when it writes none.
    pub(crate) fn parse(text: &'a str) -> Option<Self> {
        let s = text.trim();
        if s.is_empty() {
            return None;
        }
        if s.eq_ignore_ascii_case("nan")
            || s.eq_ignore_ascii_case("+nan")
            || s.eq_ignore_ascii_case("-nan")
        {
            return Some(Self::Nan);
        }
        if s.eq_ignore_ascii_case("inf")
            || s.eq_ignore_ascii_case("+inf")
            || s.eq_ignore_ascii_case("infinity")
            || s.eq_ignore_ascii_case("+infinity")
        {
            return Some(Self::PosInf);
        }
        if s.eq_ignore_ascii_case("-inf") || s.eq_ignore_ascii_case("-infinity") {
            return Some(Self::NegInf);
        }

        let (negative, rest) = if let Some(r) = s.strip_prefix('-') {
            (true, r)
        } else if let Some(r) = s.strip_prefix('+') {
            (false, r)
        } else {
            (false, s)
        };

        let (mantissa, exp) = match rest.find(['e', 'E']) {
            Some(pos) => {
                let exp_str = &rest[pos + 1..];
                if exp_str.is_empty() {
                    return None;
                }
                let exp_digits = exp_str.strip_prefix(['+', '-']).unwrap_or(exp_str);
                if exp_digits.is_empty() || !exp_digits.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                let exp_val = exp_str.parse::<i64>().ok()?;
                (&rest[..pos], exp_val)
            }
            None => (rest, 0_i64),
        };

        let (whole, fraction) = match mantissa.find('.') {
            Some(pos) => {
                let after = &mantissa[pos + 1..];
                if after.contains('.') {
                    return None;
                }
                (&mantissa[..pos], after)
            }
            None => (mantissa, ""),
        };

        if (whole.is_empty() && fraction.is_empty())
            || !whole.bytes().all(|b| b.is_ascii_digit())
            || !fraction.bytes().all(|b| b.is_ascii_digit())
        {
            return None;
        }

        // The `i`-th digit of the mantissa, the dot left out.
        let digit = |i: usize| -> u8 {
            if i < whole.len() {
                whole.as_bytes()[i] - b'0'
            } else {
                fraction.as_bytes()[i - whole.len()] - b'0'
            }
        };
        let total = whole.len() + fraction.len();
        let Some(first) = (0..total).find(|&i| digit(i) != 0) else {
            return Some(Self::Zero);
        };
        let len = (first..total)
            .rev()
            .find(|&i| digit(i) != 0)
            .map_or(0, |last| last - first + 1);
        let dot_pos = i64::try_from(whole.len()).ok()?;
        let exp10 = dot_pos
            .checked_sub(i64::try_from(first).ok()?)?
            .checked_add(exp)?;
        Some(Self::Finite {
            negative,
            whole,
            fraction,
            first,
            len,
            exp10,
        })
    }

    /// The `k`-th significant digit, counted from zero.
    pub(crate) fn digit(self, k: usize) -> u8 {
        let Self::Finite {
            whole,
            fraction,
            first,
            ..
        } = self
        else {
            return 0;
        };
        let i = first + k;
        if i < whole.len() {
            whole.as_bytes()[i] - b'0'
        } else {
            fraction.as_bytes()[i - whole.len()] - b'0'
        }
    }
}

/// Two decimals written as text, by their value. Nothing is allocated: the
/// exponents decide, then the digits, the shorter padded with zeros.
pub(crate) fn cmp_decimal_ref(a: DecimalRef, b: DecimalRef) -> std::cmp::Ordering {
    use DecimalRef as D;
    use std::cmp::Ordering;
    let tier = |d: D| -> u8 {
        match d {
            D::NegInf => 0,
            D::Finite { negative: true, .. } => 1,
            D::Zero => 2,
            D::Finite {
                negative: false, ..
            } => 3,
            D::PosInf => 4,
            D::Nan => 5,
        }
    };
    let by_tier = tier(a).cmp(&tier(b));
    if by_tier != Ordering::Equal {
        return by_tier;
    }
    let (
        D::Finite {
            negative,
            exp10: exp_a,
            len: len_a,
            ..
        },
        D::Finite {
            exp10: exp_b,
            len: len_b,
            ..
        },
    ) = (a, b)
    else {
        return Ordering::Equal;
    };
    let by_exponent = exp_a.cmp(&exp_b);
    if by_exponent != Ordering::Equal {
        return if negative {
            by_exponent.reverse()
        } else {
            by_exponent
        };
    }
    for k in 0..len_a.max(len_b) {
        let digit_a = if k < len_a { a.digit(k) } else { 0 };
        let digit_b = if k < len_b { b.digit(k) } else { 0 };
        let by_digit = digit_a.cmp(&digit_b);
        if by_digit != Ordering::Equal {
            return if negative {
                by_digit.reverse()
            } else {
                by_digit
            };
        }
    }
    Ordering::Equal
}
