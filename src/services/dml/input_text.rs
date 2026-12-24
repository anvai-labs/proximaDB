//! How PostgreSQL's input functions read the text of a date, a time and a
//! timestamp (a UUID's reader is `proximadb_data_model::parse_uuid_text`).
//!
//! Strict on purpose. A general parser accepts spellings PostgreSQL refuses or
//! reads as another value (`26-01-15` as year 26, a signed year, `urn:uuid:…`),
//! and in the `WHERE` of a DELETE that is other rows gone. What PostgreSQL
//! accepts and this does not read (`today`, `infinity`, `20260115`, a named
//! zone) is refused as not supported, never guessed.

use proximadb_catalog::relational::{RelationalConstraintKind, RelationalConstraintViolation};
use proximadb_data_model::ProximaType;

/// Microseconds in a day.
pub(super) const DAY_MICROSECONDS: i64 = 86_400_000_000;

/// Why a text was not read as a date or time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Refusal {
    /// It names no date or time (22007).
    Syntax,
    /// A field is out of its range (22008).
    Field,
    /// Possibly PostgreSQL's, but not a spelling read here (0A000).
    Unsupported,
}

/// The fields of a date-and-time text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Fields {
    /// Days since 1970-01-01.
    days: i64,
    /// Microseconds since midnight; a whole day for `24:00:00`.
    time: i64,
    /// The zone's offset east of UTC, in seconds, where one is written.
    offset: Option<i64>,
}

/// A text read from its start.
struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn eat(&mut self, byte: u8) -> bool {
        let eaten = self.0.first() == Some(&byte);
        if eaten {
            self.0 = &self.0[1..];
        }
        eaten
    }

    fn eat_spaces(&mut self) -> bool {
        let before = self.0.len();
        while self.eat(b' ') {}
        self.0.len() != before
    }

    /// The digits here, at least one and at most `most`: their value and count.
    fn digits(&mut self, most: usize) -> Option<(i64, usize)> {
        let count = self
            .0
            .iter()
            .take_while(|byte| byte.is_ascii_digit())
            .count();
        if count == 0 || count > most {
            return None;
        }
        let (digits, rest) = self.0.split_at(count);
        self.0 = rest;
        let value = digits
            .iter()
            .fold(0, |value, digit| value * 10 + i64::from(digit - b'0'));
        Some((value, count))
    }

    fn field(&mut self) -> Result<i64, Refusal> {
        self.digits(2)
            .map(|(value, _)| value)
            .ok_or(Refusal::Unsupported)
    }

    /// `YYYY-MM-DD`: a year of four digits, a month and a day of one or two.
    /// PostgreSQL reads a year of two digits as another one.
    fn date(&mut self) -> Result<i64, Refusal> {
        let Some((year, 4)) = self.digits(4) else {
            return Err(Refusal::Unsupported);
        };
        if !self.eat(b'-') {
            return Err(Refusal::Unsupported);
        }
        let month = self.field()?;
        if !self.eat(b'-') {
            return Err(Refusal::Unsupported);
        }
        let day = self.field()?;
        let date = i32::try_from(year)
            .ok()
            .filter(|year| *year >= 1)
            .zip(u32::try_from(month).ok().zip(u32::try_from(day).ok()))
            .and_then(|(year, (month, day))| chrono::NaiveDate::from_ymd_opt(year, month, day))
            .ok_or(Refusal::Field)?;
        Ok(date
            .signed_duration_since(chrono::NaiveDate::default())
            .num_days())
    }

    /// `HH:MM[:SS[.fraction]]`, the fraction rounded to the microsecond (half
    /// to even). `24:00:00` ends its day and a second of 60 starts the next
    /// minute.
    fn time(&mut self) -> Result<i64, Refusal> {
        let hour = self.field()?;
        if !self.eat(b':') {
            return Err(Refusal::Unsupported);
        }
        let minute = self.field()?;
        let (mut second, mut micros) = (0, 0);
        if self.eat(b':') {
            second = self.field()?;
            if self.eat(b'.') {
                micros = self.fraction();
            }
        }
        let past_midnight = hour == 24 && (minute, second, micros) != (0, 0, 0);
        if hour > 24 || past_midnight || minute > 59 || second > 60 {
            return Err(Refusal::Field);
        }
        Ok((hour * 3_600 + minute * 60 + second) * 1_000_000 + micros)
    }

    fn fraction(&mut self) -> i64 {
        let count = self
            .0
            .iter()
            .take_while(|byte| byte.is_ascii_digit())
            .count();
        let (digits, rest) = self.0.split_at(count);
        self.0 = rest;
        let (kept, dropped) = digits.split_at(count.min(6));
        let micros = (0..6).fold(0, |value, place| {
            value * 10 + kept.get(place).map_or(0, |digit| i64::from(digit - b'0'))
        });
        let above_half = match dropped.split_first() {
            None | Some((b'0'..=b'4', _)) => false,
            Some((b'5', rest)) => micros % 2 == 1 || rest.iter().any(|digit| *digit != b'0'),
            Some(_) => true,
        };
        micros + i64::from(above_half)
    }

    /// `Z`, `±HH`, `±HH:MM`, `±HH:MM:SS` or `±HHMM`, below 16 hours.
    fn offset(&mut self) -> Result<Option<i64>, Refusal> {
        if self.eat(b'Z') || self.eat(b'z') {
            return Ok(Some(0));
        }
        let sign = if self.eat(b'+') {
            1
        } else if self.eat(b'-') {
            -1
        } else {
            return Ok(None);
        };
        let (hour, minute, second) = match self.digits(4).ok_or(Refusal::Unsupported)? {
            (joined, 4) => (joined / 100, joined % 100, 0),
            (hour, 1 | 2) => {
                let minute = if self.eat(b':') { self.field()? } else { 0 };
                let second = if self.eat(b':') { self.field()? } else { 0 };
                (hour, minute, second)
            }
            _ => return Err(Refusal::Unsupported),
        };
        if hour > 15 || minute > 59 || second > 59 {
            return Err(Refusal::Field);
        }
        Ok(Some(sign * (hour * 3_600 + minute * 60 + second)))
    }

    fn end(&self) -> Result<(), Refusal> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(Refusal::Unsupported)
        }
    }

    /// The offset, and nothing after it.
    fn trailing_offset(&mut self) -> Result<Option<i64>, Refusal> {
        self.eat_spaces();
        let offset = self.offset()?;
        self.end()?;
        Ok(offset)
    }
}

/// Tell a text that names no date or time from a spelling not read here.
fn classified(text: &str, refusal: Refusal) -> Refusal {
    const WORDS: [&str; 9] = [
        "infinity",
        "-infinity",
        "+infinity",
        "now",
        "today",
        "tomorrow",
        "yesterday",
        "epoch",
        "allballs",
    ];
    let names_a_time = text.bytes().any(|byte| byte.is_ascii_digit())
        || WORDS.iter().any(|word| text.eq_ignore_ascii_case(word));
    if refusal == Refusal::Unsupported && !names_a_time {
        Refusal::Syntax
    } else {
        refusal
    }
}

fn date_and_time(text: &str) -> Result<Fields, Refusal> {
    let mut reader = Reader(text.as_bytes());
    let days = reader.date()?;
    if reader.0.is_empty() {
        return Ok(Fields {
            days,
            time: 0,
            offset: None,
        });
    }
    if !(reader.eat(b'T') || reader.eat(b't') || reader.eat_spaces()) {
        return Err(Refusal::Unsupported);
    }
    let time = reader.time()?;
    let offset = reader.trailing_offset()?;
    Ok(Fields { days, time, offset })
}

/// Microseconds since midnight. A zone is read and, as for PostgreSQL's
/// `time`, has no effect.
fn time_of_day(text: &str) -> Result<i64, Refusal> {
    let mut reader = Reader(text.as_bytes());
    let time = reader.time()?;
    reader.trailing_offset()?;
    Ok(time)
}

fn refused(data_type: &ProximaType, text: &str, refusal: Refusal) -> anyhow::Error {
    let (kind, message) = match refusal {
        Refusal::Syntax => (
            RelationalConstraintKind::InvalidDatetimeFormat,
            format!(
                "invalid input syntax for type {}: \"{text}\"",
                match data_type {
                    // As the input functions name them.
                    ProximaType::Timestamp(_) => "timestamp".to_string(),
                    data_type => super::pg_type_name(data_type),
                }
            ),
        ),
        Refusal::Field => (
            RelationalConstraintKind::DatetimeFieldOverflow,
            format!("date/time field value out of range: \"{text}\""),
        ),
        Refusal::Unsupported => (
            RelationalConstraintKind::FeatureNotSupported,
            format!(
                "date/time text \"{text}\" is not supported; \
                 write YYYY-MM-DD, HH:MM:SS or YYYY-MM-DD HH:MM:SS[+HH:MM]"
            ),
        ),
    };
    RelationalConstraintViolation::new(kind, message).into()
}

fn read<T>(
    data_type: &ProximaType,
    text: &str,
    reader: impl FnOnce(&str) -> Result<T, Refusal>,
) -> anyhow::Result<T> {
    let trimmed = super::pg_trim_space(text);
    reader(trimmed).map_err(|refusal| refused(data_type, text, classified(trimmed, refusal)))
}

/// A date, time or timestamp text as its type counts it, in microseconds:
/// since 1970-01-01, or since midnight for a TIME. A TIMESTAMP and a DATE
/// ignore a written zone, as PostgreSQL's do, and a DATE a time of day; a
/// TIMESTAMPTZ is the instant it names (UTC where no zone is written). `None`
/// for any other type.
pub(super) fn temporal_microseconds(
    data_type: &ProximaType,
    text: &str,
) -> Option<anyhow::Result<i64>> {
    let instant = |fields: Fields| fields.days * DAY_MICROSECONDS + fields.time;
    Some(match data_type {
        ProximaType::Date => {
            read(data_type, text, date_and_time).map(|fields| fields.days * DAY_MICROSECONDS)
        }
        ProximaType::Timestamp(_) => read(data_type, text, date_and_time).map(instant),
        ProximaType::TimestampTz(_) => read(data_type, text, date_and_time)
            .map(|fields| instant(fields) - fields.offset.unwrap_or(0) * 1_000_000),
        ProximaType::Time(_) => read(data_type, text, time_of_day),
        _ => return None,
    })
}

/// The day a text assigned to a DATE column names, since 1970-01-01. Its time
/// of day and zone are dropped, as PostgreSQL drops them.
pub(super) fn date_days(text: &str) -> anyhow::Result<i32> {
    let days = read(&ProximaType::Date, text, date_and_time)?.days;
    Ok(i32::try_from(days)?)
}

/// `micros` rounded to `precision` fraction digits as PostgreSQL rounds a
/// `timestamp(p)` or a `time(p)`: half away from its zero, which is the year
/// 2000 for a timestamp and midnight for a time.
fn rounded(data_type: &ProximaType, micros: i64, precision: Option<u64>) -> i64 {
    const YEAR_2000: i64 = 946_684_800_000_000;
    let Some(digits @ 0..6) = precision.and_then(|digits| u32::try_from(digits).ok()) else {
        return micros;
    };
    let zero = match data_type {
        ProximaType::Time(_) => 0,
        _ => YEAR_2000,
    };
    let unit = 10_i64.pow(6 - digits);
    let distance = micros - zero;
    let units = (distance.abs() + unit / 2) / unit;
    zero + distance.signum() * units * unit
}

/// [`canonical_text_at`] every fraction digit PostgreSQL keeps.
pub(crate) fn canonical_text(
    data_type: &ProximaType,
    text: &str,
) -> anyhow::Result<Option<String>> {
    canonical_text_at(data_type, text, None)
}

/// The text PostgreSQL's output function gives `text` read as a DATE, TIME,
/// TIMESTAMP, TIMESTAMPTZ or UUID, of `precision` fraction digits. A literal or a parameter that states its type
/// (`TIMESTAMPTZ '… 10:00:00+05'`) is read by that type first and assigned to
/// or compared with a column of another one afterwards, so it goes on in this
/// form: the column's own reader then finds the value the type had.
/// `Ok(None)` for a type whose text is not read here.
pub(crate) fn canonical_text_at(
    data_type: &ProximaType,
    text: &str,
    precision: Option<u64>,
) -> anyhow::Result<Option<String>> {
    if matches!(data_type, ProximaType::Uuid) {
        return proximadb_data_model::parse_uuid_text(text)
            .map(|bytes| Some(proximadb_data_model::uuid_text(&bytes)))
            .ok_or_else(|| {
                RelationalConstraintViolation::new(
                    RelationalConstraintKind::InvalidTextRepresentation,
                    format!("invalid input syntax for type uuid: \"{text}\""),
                )
                .into()
            });
    }
    if matches!(data_type, ProximaType::Date) {
        let fields = read(data_type, text, date_and_time)?;
        return calendar_text(fields.days * DAY_MICROSECONDS, "%Y-%m-%d").map(Some);
    }
    if !matches!(
        data_type,
        ProximaType::Time(_) | ProximaType::Timestamp(_) | ProximaType::TimestampTz(_)
    ) {
        return Ok(None);
    }
    temporal_microseconds(data_type, text)
        .transpose()?
        .map(|micros| temporal_output(data_type, rounded(data_type, micros, precision)))
        .transpose()
}

/// The text PostgreSQL prints a DATE, TIME, TIMESTAMP or TIMESTAMPTZ (in UTC)
/// as, from its microseconds since 1970-01-01 or, for a TIME, midnight.
pub(super) fn temporal_output(data_type: &ProximaType, micros: i64) -> anyhow::Result<String> {
    let mut output = match data_type {
        ProximaType::Date => return calendar_text(micros, "%Y-%m-%d"),
        // 24:00:00 is a time of its own.
        ProximaType::Time(_) => {
            let seconds = micros.div_euclid(1_000_000);
            let (minutes, hours) = (seconds / 60 % 60, seconds / 3_600);
            format!("{hours:02}:{minutes:02}:{:02}", seconds % 60)
        }
        _ => calendar_text(micros, "%Y-%m-%d %H:%M:%S")?,
    };
    let fraction = micros.rem_euclid(1_000_000);
    if fraction != 0 {
        output.push_str(format!(".{fraction:06}").trim_end_matches('0'));
    }
    if matches!(data_type, ProximaType::TimestampTz(_)) {
        output.push_str("+00");
    }
    Ok(output)
}

fn calendar_text(micros: i64, format: &str) -> anyhow::Result<String> {
    chrono::DateTime::from_timestamp_micros(micros)
        .map(|at| at.naive_utc().format(format).to_string())
        .ok_or_else(|| anyhow::anyhow!("a timestamp of {micros} microseconds is out of range"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proximadb_catalog::relational::find_relational_constraint_violation;
    use proximadb_data_model::TimeUnit::Millisecond;

    const TIMESTAMP: ProximaType = ProximaType::Timestamp(Millisecond);
    const TIMESTAMPTZ: ProximaType = ProximaType::TimestampTz(Millisecond);

    fn sqlstate(error: &anyhow::Error) -> &'static str {
        find_relational_constraint_violation(error).map_or("none", |violation| violation.sqlstate())
    }

    /// Every answer is PostgreSQL 19.0's (`SELECT '…'::timestamp(p)`, `::time(p)`).
    #[test]
    fn a_precision_rounds_as_postgresql_rounds() {
        const TIME: ProximaType = ProximaType::Time(Millisecond);
        for (data_type, text, precision, expected) in [
            (TIMESTAMP, "2026-01-15 23:59:59.5", 0, "2026-01-16 00:00:00"),
            (
                TIMESTAMP,
                "2026-01-15 10:00:00.123456",
                3,
                "2026-01-15 10:00:00.123",
            ),
            (
                TIMESTAMP,
                "2026-01-15 10:00:00.123456",
                5,
                "2026-01-15 10:00:00.12346",
            ),
            (
                TIMESTAMP,
                "2026-01-15 10:00:00.123456",
                9,
                "2026-01-15 10:00:00.123456",
            ),
            (
                TIMESTAMP,
                "2026-01-15 10:00:00.0005",
                3,
                "2026-01-15 10:00:00.001",
            ),
            (TIMESTAMP, "1999-12-31 23:59:59.5", 0, "1999-12-31 23:59:59"),
            (
                TIMESTAMP,
                "1960-05-05 01:02:03.4995",
                3,
                "1960-05-05 01:02:03.499",
            ),
            (
                TIMESTAMP,
                "1960-05-05 01:02:03.0005",
                3,
                "1960-05-05 01:02:03",
            ),
            (TIMESTAMP, "0044-03-15 10:00:00.5", 0, "0044-03-15 10:00:00"),
            (TIME, "10:00:00.7", 0, "10:00:01"),
            (TIME, "23:59:59.5", 0, "24:00:00"),
            (TIME, "10:00:00.0005", 3, "10:00:00.001"),
            (TIME, "5:00", 3, "05:00:00"),
            (TIME, "24:00:00", 0, "24:00:00"),
        ] {
            let read = canonical_text_at(&data_type, text, Some(precision)).expect(text);
            assert_eq!(read.as_deref(), Some(expected), "{text} at {precision}");
        }
    }

    /// Every answer is PostgreSQL 19.0's (`SELECT '…'::timestamp`, time zone UTC).
    #[test]
    fn timestamps_and_dates_read_as_postgresql_reads_them() {
        for (data_type, text, expected) in [
            (TIMESTAMP, "2026-01-15 10:00", "2026-01-15 10:00:00"),
            (TIMESTAMP, "2026-01-15 24:00:00", "2026-01-16 00:00:00"),
            (TIMESTAMP, "2026-01-15 10:00:60", "2026-01-15 10:01:00"),
            (TIMESTAMP, "2026-01-15 10:00:60.5", "2026-01-15 10:01:00.5"),
            (TIMESTAMP, "2026-01-15 10:00:00+05", "2026-01-15 10:00:00"),
            (TIMESTAMP, "2026-01-15 10:00:00 +05", "2026-01-15 10:00:00"),
            (TIMESTAMP, "2026-01-15 10:00:00-0530", "2026-01-15 10:00:00"),
            (TIMESTAMP, "2026-01-15 10:00:00Z", "2026-01-15 10:00:00"),
            (TIMESTAMP, "2026-01-15 10:00:00.", "2026-01-15 10:00:00"),
            (
                TIMESTAMP,
                "2026-01-15 10:00:00.1234565",
                "2026-01-15 10:00:00.123456",
            ),
            (
                TIMESTAMP,
                "2026-01-15 10:00:00.1234575",
                "2026-01-15 10:00:00.123458",
            ),
            (
                TIMESTAMP,
                "2026-01-15 10:00:00.9999999",
                "2026-01-15 10:00:01",
            ),
            (TIMESTAMP, " 2026-1-5T1:2:3 ", "2026-01-05 01:02:03"),
            (
                TIMESTAMPTZ,
                "2026-01-15 10:00:00+05",
                "2026-01-15 05:00:00+00",
            ),
            (
                TIMESTAMPTZ,
                "2026-01-15 10:00:00-05:30:15",
                "2026-01-15 15:30:15+00",
            ),
            (TIMESTAMPTZ, "2026-01-15 10:00:00", "2026-01-15 10:00:00+00"),
            (ProximaType::Date, "2026-1-5", "2026-01-05"),
            (ProximaType::Date, "2026-01-15 24:00:00", "2026-01-15"),
            (ProximaType::Date, "2026-01-15 00:00:00+05", "2026-01-15"),
        ] {
            assert_eq!(
                canonical_text(&data_type, text).expect(text).as_deref(),
                Some(expected),
                "{text}"
            );
        }
        // A DATE drops a time of day, assigned or compared.
        let text = "1970-01-02 10:00:00";
        assert_eq!(date_days(text).expect("a date"), 1);
        let compared = temporal_microseconds(&ProximaType::Date, text).expect("a DATE");
        assert_eq!(compared.expect(text), DAY_MICROSECONDS);
        let time = ProximaType::Time(Millisecond);
        for (text, expected) in [
            ("10:00", 36_000_000_000),
            ("24:00:00", DAY_MICROSECONDS),
            ("23:59:59.9999999", DAY_MICROSECONDS),
            ("10:00:00+05", 36_000_000_000),
            ("1:2:3.5", 3_723_500_000),
        ] {
            let read = temporal_microseconds(&time, text).expect("a TIME");
            assert_eq!(read.expect(text), expected, "{text}");
        }
    }

    /// PostgreSQL refuses the 22007 and 22008 rows with the same code. It
    /// reads or refuses the 0A000 rows by rules this reader does not have;
    /// `26-01-15` read as year 26 made `d > '26-01-15'` true of every row.
    #[test]
    fn other_date_and_time_text_is_refused() {
        let time = ProximaType::Time(Millisecond);
        for (data_type, text, code) in [
            (&ProximaType::Date, "", "22007"),
            (&ProximaType::Date, "soon", "22007"),
            (&TIMESTAMP, "x", "22007"),
            (&time, "x", "22007"),
            (&ProximaType::Date, "0000-01-01", "22008"),
            (&ProximaType::Date, "2026-13-01", "22008"),
            (&ProximaType::Date, "2026-02-30", "22008"),
            (&TIMESTAMP, "2026-01-15 24:00:01", "22008"),
            (&TIMESTAMP, "2026-01-15 10:60:00", "22008"),
            (&TIMESTAMP, "2026-01-15 10:00:61", "22008"),
            (&TIMESTAMPTZ, "2026-01-15 10:00:00+16", "22008"),
            (&time, "25:00:00", "22008"),
            (&ProximaType::Date, "26-01-15", "0A000"),
            (&ProximaType::Date, "1-1-1", "0A000"),
            (&ProximaType::Date, "-2026-01-15", "0A000"),
            (&ProximaType::Date, "+2026-01-15", "0A000"),
            (&ProximaType::Date, "10000-01-01", "0A000"),
            (&ProximaType::Date, "20260115", "0A000"),
            (&ProximaType::Date, "today", "0A000"),
            (&TIMESTAMP, "-infinity", "0A000"),
            (&TIMESTAMP, "2026-01-15 10:00:00 UTC", "0A000"),
            (&time, "99999999999999999999:00", "0A000"),
        ] {
            let error = temporal_microseconds(data_type, text)
                .expect("a date or time type")
                .expect_err(text);
            assert_eq!(sqlstate(&error), code, "{text}: {error}");
        }
    }

    #[test]
    fn uuids_read_as_postgresql_reads_them() {
        const CANONICAL: &str = "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11";
        for text in [
            CANONICAL,
            "A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11",
            "{a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11}",
            "a0eebc999c0b4ef8bb6d6bb9bd380a11",
            "{a0eebc999c0b4ef8bb6d6bb9bd380a11}",
            "a0ee-bc99-9c0b-4ef8-bb6d-6bb9-bd38-0a11",
        ] {
            assert_eq!(
                proximadb_data_model::parse_uuid_text(text)
                    .map(|bytes| proximadb_data_model::uuid_text(&bytes))
                    .as_deref(),
                Some(CANONICAL),
                "{text}"
            );
        }
        for text in [
            "",
            "nope",
            " a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11",
            "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11 ",
            "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11-",
            "a0eebc99--9c0b-4ef8-bb6d-6bb9bd380a11",
            "a0-eebc999c0b4ef8bb6d6bb9bd380a11",
            "{a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11",
            "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11}",
            "urn:uuid:a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11",
            "é0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11",
        ] {
            assert_eq!(proximadb_data_model::parse_uuid_text(text), None, "{text}");
        }
    }
}
