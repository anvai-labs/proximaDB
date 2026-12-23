//! `COPY table FROM STDIN`: the statement, the payload formats and the write.
//!
//! A SQL table takes text and CSV rows through the INSERT statement, so a COPY
//! has INSERT's types, constraints, defaults and SQLSTATEs, and stores all of
//! its rows or none. A collection created over REST or an SDK takes
//! `id, vector` rows (also as Arrow IPC or PostgreSQL binary) through the
//! insert-only vector path (TD-PGWIRE-COPY-1). What cannot be read or stored is
//! an error, never a smaller row count (TD-PGWIRE-COPY-2).
use std::sync::Arc;

use anyhow::Result;
use bytes::{Buf, BufMut};
use proximadb_catalog::collection_keys::COLLECTION_NAME_PROPERTY;
use proximadb_records::{EmbeddingCell, ProximaRecord};
use sqlparser::ast::{
    CopyLegacyCsvOption, CopyLegacyOption, CopyOption, CopySource, CopyTarget, Statement,
};
use sqlparser::dialect::GenericDialect;
use tracing::{debug, info};

use super::{AutocommitFailure, DmlVerb, FatalSent, MAX_PGWIRE_MESSAGE_LEN, PostgresProtocol};
use crate::network::arrow_ipc::ArrowProtoCodec;
use crate::query::sql_frontend::admission::parse_admitted;
use crate::query::sql_frontend::parser::{unquote_identifier_text, unquote_object_name};
use crate::services::DmlService;
use crate::services::dml::{DmlStatement, SqlValueLiteral};
use crate::storage::tenant::context::TenantContext;

/// A COPY is one batch in memory, and an empty field costs far more there than
/// its byte in the payload, so rows are bounded beside bytes.
const MAX_COPY_ROWS: usize = if cfg!(test) { 1_000 } else { 1_000_000 };
/// For a header, and for a vector written without quotes, one field per element.
const MAX_UNDECLARED_FIELDS: usize = 100_000;
const MAX_COPY_BYTES: usize = MAX_PGWIRE_MESSAGE_LEN as usize;

/// A refused COPY: what the client's ErrorResponse says.
#[derive(Debug, PartialEq, Eq)]
struct CopyError {
    sqlstate: &'static str,
    message: String,
}

impl CopyError {
    fn new(sqlstate: &'static str, message: impl Into<String>) -> Self {
        Self {
            sqlstate,
            message: message.into(),
        }
    }

    fn unsupported(what: impl std::fmt::Display) -> Self {
        Self::new("0A000", format!("{what} is not supported"))
    }

    /// Refuses the row after `rows` when the COPY is full.
    fn room_after(rows: usize) -> Result<(), Self> {
        if rows < MAX_COPY_ROWS {
            Ok(())
        } else {
            Err(Self::too_large())
        }
    }

    fn too_large() -> Self {
        Self::new(
            "54000",
            format!(
                "a COPY takes at most {MAX_COPY_ROWS} rows and {MAX_COPY_BYTES} bytes; send several"
            ),
        )
    }

    /// Refuses the field after `fields` when the row has `most` already.
    fn field_after(fields: &[Option<String>], most: usize, line: usize) -> Result<(), Self> {
        if fields.len() < most {
            Ok(())
        } else {
            let what = "extra data after last expected column";
            Err(Self::bad_format(line, what))
        }
    }

    /// PostgreSQL's bad_copy_file_format.
    fn bad_format(line: usize, what: impl std::fmt::Display) -> Self {
        Self::new("22P04", format!("{what} (COPY line {line})"))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CopyFormat {
    Text,
    Csv,
    /// PostgreSQL's binary format.
    Binary,
    /// Arrow IPC stream, a ProximaDB extension.
    Arrow,
}

#[derive(Debug, PartialEq, Eq)]
struct CopyStatement {
    table: String,
    columns: Vec<String>,
    format: CopyFormat,
    delimiter: u8,
    null: String,
    header: bool,
    quote: u8,
    escape: u8,
}

/// One payload row; `None` is NULL.
#[derive(Debug, PartialEq, Eq)]
struct CopyRow {
    line: usize,
    fields: Vec<Option<String>>,
}

type ReadRow = (Vec<Option<String>>, usize, usize);

impl CopyStatement {
    fn parse(sql: &str) -> Result<Self, CopyError> {
        let mut statements = parse_admitted(sql, &GenericDialect)
            .map_err(|error| CopyError::new(error.sqlstate(), error.to_string()))?;
        let (
            Some(Statement::Copy {
                source,
                to,
                target,
                options,
                legacy_options,
                ..
            }),
            true,
        ) = (statements.pop(), statements.is_empty())
        else {
            return Err(CopyError::new("42601", "expected one COPY statement"));
        };
        if to {
            return Err(CopyError::unsupported("COPY TO (use SELECT)"));
        }
        if target != CopyTarget::Stdin {
            return Err(CopyError::unsupported(
                "COPY FROM a server file or program (use FROM STDIN)",
            ));
        }
        let CopySource::Table {
            table_name,
            columns,
        } = source
        else {
            return Err(CopyError::unsupported("COPY FROM with a query"));
        };

        let mut format = CopyFormat::Text;
        let (mut delimiter, mut null, mut quote, mut escape) = (None, None, None, None);
        let mut header = false;
        for option in options {
            match option {
                CopyOption::Format(name) => {
                    format = match name.value.to_ascii_lowercase().as_str() {
                        "text" => CopyFormat::Text,
                        "csv" => CopyFormat::Csv,
                        "binary" => CopyFormat::Binary,
                        "arrow" => CopyFormat::Arrow,
                        other => {
                            return Err(CopyError::new(
                                "22023",
                                format!("COPY format \"{other}\" not recognized"),
                            ));
                        }
                    }
                }
                CopyOption::Delimiter(value) => delimiter = Some(value),
                CopyOption::Null(value) => null = Some(value),
                CopyOption::Header(value) => header = value,
                CopyOption::Quote(value) => quote = Some(value),
                CopyOption::Escape(value) => escape = Some(value),
                CopyOption::Freeze(false) => {}
                CopyOption::Encoding(name)
                    if name.eq_ignore_ascii_case("utf8") || name.eq_ignore_ascii_case("utf-8") => {}
                other => return Err(CopyError::unsupported(format!("COPY option {other}"))),
            }
        }
        for option in legacy_options {
            match option {
                CopyLegacyOption::Binary => format = CopyFormat::Binary,
                CopyLegacyOption::Delimiter(value) => delimiter = Some(value),
                CopyLegacyOption::Null(value) => null = Some(value),
                CopyLegacyOption::Header => header = true,
                CopyLegacyOption::Csv(options) => {
                    format = CopyFormat::Csv;
                    for option in options {
                        match option {
                            CopyLegacyCsvOption::Header => header = true,
                            CopyLegacyCsvOption::Quote(value) => quote = Some(value),
                            CopyLegacyCsvOption::Escape(value) => escape = Some(value),
                            other => {
                                return Err(CopyError::unsupported(format!("COPY option {other}")));
                            }
                        }
                    }
                }
                other => return Err(CopyError::unsupported(format!("COPY option {other}"))),
            }
        }

        let csv = format == CopyFormat::Csv;
        if !csv && (quote.is_some() || escape.is_some()) {
            return Err(CopyError::unsupported("COPY QUOTE or ESCAPE outside CSV"));
        }
        if !csv && format != CopyFormat::Text && (delimiter.is_some() || null.is_some() || header) {
            return Err(CopyError::unsupported(
                "COPY DELIMITER, NULL or HEADER outside text and CSV",
            ));
        }
        let one_byte = |name: &str, value: char| {
            u8::try_from(value)
                .ok()
                .filter(|byte| byte.is_ascii() && !matches!(byte, b'\n' | b'\r'))
                .ok_or_else(|| {
                    CopyError::new(
                        "22023",
                        format!("COPY {name} must be a single one-byte character"),
                    )
                })
        };
        let delimiter = one_byte(
            "delimiter",
            delimiter.unwrap_or(if csv { ',' } else { '\t' }),
        )?;
        let quote = one_byte("quote", quote.unwrap_or('"'))?;
        let escape = match escape {
            Some(value) => one_byte("escape", value)?,
            None => quote,
        };
        let reserved = if csv { quote } else { b'\\' };
        if delimiter == reserved {
            return Err(CopyError::new(
                "22023",
                format!("COPY delimiter cannot be \"{}\"", char::from(delimiter)),
            ));
        }
        Ok(Self {
            table: unquote_object_name(&table_name.to_string()),
            columns: columns
                .iter()
                .map(|column| unquote_identifier_text(&column.to_string()))
                .collect(),
            format,
            delimiter,
            null: null.unwrap_or_else(|| if csv { "" } else { "\\N" }.to_string()),
            header,
            quote,
            escape,
        })
    }

    /// The rows of a text or CSV payload, one field per name in `columns`; any
    /// number of fields when it is empty.
    fn rows(&self, data: &[u8], columns: &[String]) -> Result<Vec<CopyRow>, CopyError> {
        let csv = self.format == CopyFormat::Csv;
        let mut rows = Vec::new();
        let (mut at, mut line, mut header) = (0, 1, self.header);
        // As in PostgreSQL 18 and later, the end marker is read in text only.
        while at < data.len() && (csv || !at_end_marker(&data[at..])) {
            // A row is given up at the first field too many: a tab costs far more
            // in memory than in the payload.
            let most = if header || columns.is_empty() {
                MAX_UNDECLARED_FIELDS
            } else {
                columns.len()
            };
            let (fields, next, next_line) = if csv {
                self.csv_row(data, at, line, most)?
            } else {
                self.text_row(data, at, line, most)?
            };
            if !std::mem::take(&mut header) {
                if let Some(missing) = columns.get(fields.len()) {
                    let what = format!("missing data for column \"{missing}\"");
                    return Err(CopyError::bad_format(line, what));
                }
                CopyError::room_after(rows.len())?;
                rows.push(CopyRow { line, fields });
            }
            (at, line) = (next, next_line);
        }
        Ok(rows)
    }

    /// A finished field. `raw` is what the payload wrote, compared with the NULL
    /// marker before escapes are read; a quoted field is never NULL.
    fn field(
        &self,
        line: usize,
        raw: Option<&[u8]>,
        value: Vec<u8>,
    ) -> Result<Option<String>, CopyError> {
        if raw == Some(self.null.as_bytes()) {
            return Ok(None);
        }
        match String::from_utf8(value) {
            Ok(text) if !text.contains('\0') => Ok(Some(text)),
            _ => Err(CopyError::new(
                "22021",
                format!("invalid byte sequence for encoding \"UTF8\" (COPY line {line})"),
            )),
        }
    }

    /// The fields of the row at `at`, where the next row starts, and its line.
    fn text_row(
        &self,
        data: &[u8],
        mut at: usize,
        mut line: usize,
        most: usize,
    ) -> Result<ReadRow, CopyError> {
        let mut fields = Vec::new();
        let (mut start, mut value) = (at, Vec::new());
        loop {
            let byte = data.get(at).copied();
            let crlf = byte == Some(b'\r') && data.get(at + 1) == Some(&b'\n');
            match byte {
                Some(b'\\') => at = unescape(data, at + 1, &mut value, &mut line),
                Some(b'\r') if !crlf => {
                    return Err(CopyError::bad_format(
                        line,
                        "literal carriage return found in data",
                    ));
                }
                Some(byte) if byte != self.delimiter && byte != b'\n' && !crlf => {
                    value.push(byte);
                    at += 1;
                }
                end => {
                    CopyError::field_after(&fields, most, line)?;
                    fields.push(self.field(
                        line,
                        Some(&data[start..at]),
                        std::mem::take(&mut value),
                    )?);
                    at += if crlf { 2 } else { 1 };
                    start = at;
                    if end != Some(self.delimiter) {
                        break;
                    }
                }
            }
        }
        Ok((fields, at, line + 1))
    }

    /// See [`Self::text_row`].
    fn csv_row(
        &self,
        data: &[u8],
        mut at: usize,
        mut line: usize,
        most: usize,
    ) -> Result<ReadRow, CopyError> {
        let row_line = line;
        let mut fields = Vec::new();
        let mut value = Vec::new();
        let (mut quoted, mut in_quotes) = (false, false);
        loop {
            let Some(&byte) = data.get(at) else {
                if in_quotes {
                    return Err(CopyError::bad_format(
                        row_line,
                        "unterminated CSV quoted field",
                    ));
                }
                CopyError::field_after(&fields, most, line)?;
                let raw = (!quoted).then(|| value.clone());
                fields.push(self.field(line, raw.as_deref(), value)?);
                break;
            };
            let next = data.get(at + 1).copied();
            at += 1;
            if in_quotes {
                match next {
                    Some(escaped)
                        if byte == self.escape
                            && (escaped == self.quote || escaped == self.escape) =>
                    {
                        value.push(escaped);
                        at += 1;
                    }
                    _ if byte == self.quote => in_quotes = false,
                    _ => {
                        line += usize::from(byte == b'\n');
                        value.push(byte);
                    }
                }
                continue;
            }
            let crlf = byte == b'\r' && next == Some(b'\n');
            if byte == self.quote {
                (quoted, in_quotes) = (true, true);
            } else if byte == self.delimiter || byte == b'\n' || crlf {
                CopyError::field_after(&fields, most, line)?;
                let raw = (!quoted).then(|| value.clone());
                fields.push(self.field(line, raw.as_deref(), std::mem::take(&mut value))?);
                quoted = false;
                if byte != self.delimiter {
                    at += usize::from(crlf);
                    break;
                }
            } else if byte == b'\r' {
                return Err(CopyError::bad_format(
                    line,
                    "unquoted carriage return found in data",
                ));
            } else {
                value.push(byte);
            }
        }
        Ok((fields, at, line + 1))
    }

    /// The payload as the INSERT it stands for.
    fn into_insert(
        self,
        table_columns: Vec<String>,
        data: &[u8],
    ) -> Result<DmlStatement, CopyError> {
        let columns = if self.columns.is_empty() {
            table_columns
        } else {
            self.columns.clone()
        };
        let values = self
            .rows(data, &columns)?
            .into_iter()
            .map(|row| {
                row.fields
                    .into_iter()
                    .map(|field| field.map_or(SqlValueLiteral::Null, SqlValueLiteral::String))
                    .collect()
            })
            .collect();
        Ok(DmlStatement::Insert {
            table_name: self.table,
            columns,
            values,
        })
    }

    /// `id, vector` rows. A CSV vector may be left unquoted (`v1,[0.1,0.2]`),
    /// so everything after the id is the vector.
    fn vector_records(&self, data: &[u8]) -> Result<Vec<ProximaRecord>, CopyError> {
        self.rows(data, &[])?
            .into_iter()
            .map(|row| {
                let fields: Option<Vec<String>> = row.fields.into_iter().collect();
                let Some((id, vector)) = fields.as_deref().and_then(<[String]>::split_first) else {
                    return Err(CopyError::bad_format(row.line, "an id or a vector is NULL"));
                };
                let text = vector.join(",");
                let text = text.trim();
                let elements = text
                    .strip_prefix('[')
                    .and_then(|rest| rest.strip_suffix(']'))
                    .unwrap_or(text);
                let vector = elements
                    .split(',')
                    .map(|element| element.trim().parse::<f32>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| {
                        CopyError::new(
                            "22P02",
                            format!(
                                "invalid input syntax for type vector: \"{text}\" (COPY line {})",
                                row.line
                            ),
                        )
                    })?;
                Ok(vector_record(id.trim().to_string(), vector))
            })
            .collect()
    }
}

/// Whether `data` starts with the `\.` line that ends a text payload.
fn at_end_marker(data: &[u8]) -> bool {
    matches!(data, [b'\\', b'.'] | [b'\\', b'.', b'\n' | b'\r', ..])
}

/// Read the escape after a backslash at `at - 1`; returns where it ends.
fn unescape(data: &[u8], at: usize, value: &mut Vec<u8>, line: &mut usize) -> usize {
    let Some(&byte) = data.get(at) else {
        value.push(b'\\');
        return at;
    };
    let digits = |from: usize, radix: u32, most: usize| {
        data[from.min(data.len())..]
            .iter()
            .take(most)
            .map_while(|digit| char::from(*digit).to_digit(radix))
            .fold((0u32, 0usize), |(sum, count), digit| {
                (sum * radix + digit, count + 1)
            })
    };
    match byte {
        b'b' => value.push(8),
        b'f' => value.push(12),
        b'n' => value.push(b'\n'),
        b'r' => value.push(b'\r'),
        b't' => value.push(b'\t'),
        b'v' => value.push(11),
        b'0'..=b'7' => {
            let (code, count) = digits(at, 8, 3);
            value.push((code & 0xff) as u8);
            return at + count;
        }
        b'x' => {
            let (code, count) = digits(at + 1, 16, 2);
            value.push(if count == 0 { b'x' } else { code as u8 });
            return at + 1 + count;
        }
        other => {
            *line += usize::from(other == b'\n');
            value.push(other);
        }
    }
    at + 1
}

fn vector_record(id: String, vector: Vec<f32>) -> ProximaRecord {
    let now_ns = proximadb_kernel::time::now_unix_ns();
    ProximaRecord {
        oid: id,
        embeddings: vec![EmbeddingCell::new_fp32(
            "default",
            "vector",
            vector.len() as u32,
            vector,
        )],
        created_at_ns: now_ns,
        updated_at_ns: now_ns,
        record_version: 1,
        ..Default::default()
    }
}

/// `id, vector` tuples in PostgreSQL's binary COPY format, the vector as
/// packed float4. The trailer is required: without it the payload was cut.
fn binary_vector_records(data: &[u8]) -> Result<Vec<ProximaRecord>, CopyError> {
    let malformed = || CopyError::new("22P04", "malformed binary COPY data");
    let mut data = data
        .strip_prefix(b"PGCOPY\n\xff\r\n\x00")
        .ok_or_else(|| CopyError::new("22P04", "COPY file signature not recognized"))?;
    fn take<'a>(data: &mut &'a [u8], count: usize) -> Option<&'a [u8]> {
        let (head, rest) = data.split_at_checked(count)?;
        *data = rest;
        Some(head)
    }
    fn field<'a>(data: &mut &'a [u8]) -> Option<&'a [u8]> {
        let len = usize::try_from(take(data, 4)?.get_i32()).ok()?;
        take(data, len)
    }
    take(&mut data, 4).ok_or_else(malformed)?;
    field(&mut data).ok_or_else(malformed)?;
    let mut records = Vec::new();
    loop {
        match take(&mut data, 2).ok_or_else(malformed)?.get_i16() {
            -1 => return Ok(records),
            2 => {}
            _ => return Err(CopyError::new("22P04", "a row is an id and a vector")),
        }
        CopyError::room_after(records.len())?;
        let id = field(&mut data).ok_or_else(malformed)?;
        let id = std::str::from_utf8(id)
            .map_err(|_| malformed())?
            .to_string();
        let packed = field(&mut data).ok_or_else(malformed)?;
        let (floats, []) = packed.as_chunks::<4>() else {
            return Err(malformed());
        };
        let vector = floats.iter().map(|b| f32::from_be_bytes(*b)).collect();
        records.push(vector_record(id, vector));
    }
}

fn arrow_vector_records(data: &[u8]) -> Result<Vec<ProximaRecord>, CopyError> {
    let invalid =
        |error: String| CopyError::new("22P02", format!("Invalid Arrow IPC data: {error}"));
    let batches = arrow_ipc::reader::StreamReader::try_new(std::io::Cursor::new(data), None)
        .and_then(|reader| reader.collect::<Result<Vec<_>, _>>())
        .map_err(|error| invalid(error.to_string()))?;
    if batches.iter().map(|batch| batch.num_rows()).sum::<usize>() > MAX_COPY_ROWS {
        return Err(CopyError::too_large());
    }
    ArrowProtoCodec::batches_to_proxima_records(batches).map_err(|error| invalid(error.to_string()))
}

/// What is wrong with a column list, if anything. A name is the column spelled
/// the same way, else the only one that differs in case, as in INSERT.
fn bad_column_list(list: &[String], table_columns: &[String], table: &str) -> Option<CopyError> {
    let mut seen = std::collections::HashSet::new();
    list.iter().find_map(|name| {
        let exact = table_columns.iter().position(|column| column == name);
        let column = exact.or_else(|| {
            let mut folded =
                (0..table_columns.len()).filter(|&at| table_columns[at].eq_ignore_ascii_case(name));
            folded.next().filter(|_| folded.next().is_none())
        });
        let (sqlstate, message) = match column {
            None => (
                "42703",
                format!("column \"{name}\" of relation \"{table}\" does not exist"),
            ),
            Some(at) if !seen.insert(at) => (
                "42701",
                format!("column \"{name}\" specified more than once"),
            ),
            Some(_) => return None,
        };
        Some(CopyError::new(sqlstate, message))
    })
}

impl PostgresProtocol {
    pub(super) async fn execute_copy(&mut self, query: &str) -> Result<()> {
        let statement = match CopyStatement::parse(query) {
            Ok(statement) => statement,
            Err(error) => return self.send_copy_error(error).await,
        };
        let Some(dml_service) = self.dml_service.clone() else {
            return self
                .send_copy_error(CopyError::unsupported("COPY without a catalog"))
                .await;
        };
        // Every refusal that does not need the payload comes before
        // CopyInResponse, so a client never streams it in vain.
        let table = statement.table.clone();
        let Some(tenant) = self
            .gate_dml_target(&dml_service, &table, Some(DmlVerb::Copy.gate_phrase()))
            .await?
        else {
            return Ok(());
        };
        let schema = match dml_service
            .resolve_relational_schema(&table, Some(tenant.as_str()))
            .await
        {
            Ok(schema) => schema,
            Err(error) => return self.send_dml_statement_error(DmlVerb::Copy, error).await,
        };
        let tenant_ctx = TenantContext::for_tenant_id(tenant.clone());
        let is_collection = proximadb_catalog::table_properties::is_collection(&schema);
        let row_format = matches!(statement.format, CopyFormat::Text | CopyFormat::Csv);
        let columns: Vec<String> = schema.columns.iter().map(|c| c.name.clone()).collect();
        let refused = if is_collection {
            (!statement.columns.is_empty())
                .then(|| CopyError::unsupported("a column list in COPY into a collection"))
        } else if row_format {
            bad_column_list(&statement.columns, &columns, &table)
        } else {
            Some(CopyError::unsupported(
                "COPY into a SQL table in a format other than text or CSV",
            ))
        };
        if let Some(error) = refused {
            return self.send_copy_error(error).await;
        }

        let width = if is_collection {
            2
        } else if statement.columns.is_empty() {
            columns.len()
        } else {
            statement.columns.len()
        };
        self.send_copy_in_response(!row_format, width).await?;
        let data = match self.receive_copy_data().await? {
            Ok(data) => data,
            Err(error) => return self.send_copy_error(error).await,
        };

        if is_collection {
            let records = match statement.format {
                CopyFormat::Text | CopyFormat::Csv => statement.vector_records(&data),
                CopyFormat::Binary => binary_vector_records(&data),
                CopyFormat::Arrow => arrow_vector_records(&data),
            };
            let written = match records {
                // `schema.name` is only the last part of `ns.docs`.
                Ok(records) => {
                    let name = schema.properties.get(COLLECTION_NAME_PROPERTY);
                    self.copy_insert(name.unwrap_or(&table), records, &tenant_ctx)
                        .await
                }
                Err(error) => Err(error),
            };
            return match written {
                Ok(rows) => self.send_copy_complete(&table, rows as u64).await,
                Err(error) => self.send_copy_error(error).await,
            };
        }
        let insert = match statement.into_insert(columns, &data) {
            Ok(insert) => insert,
            Err(error) => return self.send_copy_error(error).await,
        };
        self.copy_rows(&dml_service, insert, &tenant_ctx, &table, &tenant)
            .await
    }

    async fn copy_rows(
        &mut self,
        dml_service: &Arc<DmlService>,
        insert: DmlStatement,
        tenant_ctx: &TenantContext,
        table: &str,
        tenant: &str,
    ) -> Result<()> {
        if matches!(&insert, DmlStatement::Insert { values, .. } if values.is_empty()) {
            return self.send_copy_complete(table, 0).await;
        }
        match self
            .execute_autocommit_dml(dml_service, insert, Some(tenant_ctx), table, tenant)
            .await
        {
            Ok(result) => self.send_copy_complete(table, result.rows_affected).await,
            Err(AutocommitFailure::Atomic(error)) => {
                self.send_autocommit_atomic_failure(error).await
            }
            Err(AutocommitFailure::Statement(error)) => {
                self.send_dml_statement_error(DmlVerb::Copy, error).await
            }
        }
    }

    async fn send_copy_error(&mut self, error: CopyError) -> Result<()> {
        self.send_error("ERROR", error.sqlstate, &error.message)
            .await
    }

    async fn send_copy_complete(&mut self, table: &str, rows: u64) -> Result<()> {
        info!("COPY completed: {rows} rows inserted into '{table}'");
        self.send_command_complete(&DmlVerb::Copy.command_tag(rows))
            .await
    }

    async fn send_copy_in_response(&mut self, binary: bool, columns: usize) -> Result<()> {
        let columns = i16::try_from(columns)?;
        self.write_buffer.put_u8(b'G');
        self.write_buffer
            .put_i32(4 + 1 + 2 + i32::from(columns) * 2);
        self.write_buffer.put_i8(i8::from(binary));
        self.write_buffer.put_i16(columns);
        for _ in 0..columns {
            self.write_buffer.put_i16(i16::from(binary));
        }
        self.flush_write_buffer().await
    }

    /// The payload, or a refusal: the client's own (CopyFail), or its size. The
    /// stream is read to its end either way; when it cannot be, the connection
    /// ends.
    async fn receive_copy_data(&mut self) -> Result<Result<Vec<u8>, CopyError>> {
        let mut data = Vec::new();
        let mut too_large = false;
        loop {
            let message = self.read_byte().await?;
            let length = match self
                .read_validated_length(4, MAX_PGWIRE_MESSAGE_LEN, "COPY message")
                .await
            {
                Ok(length) => length,
                Err(error) => {
                    // The body is unread, and its bytes must not be taken for
                    // the client's next messages.
                    let CopyError { sqlstate, message } = CopyError::too_large();
                    let message = format!("{error}: {message}");
                    self.send_error("FATAL", sqlstate, &message).await?;
                    return Err(FatalSent(message).into());
                }
            };
            let body = self.read_bytes(length - 4).await?;
            match message {
                b'd' => {
                    too_large |= data.len() + body.len() > MAX_COPY_BYTES;
                    if too_large {
                        data = Vec::new();
                    } else {
                        data.extend(body);
                    }
                }
                b'c' if too_large => return Ok(Err(CopyError::too_large())),
                b'c' => {
                    debug!("COPY done, received {} bytes", data.len());
                    return Ok(Ok(data));
                }
                b'f' => {
                    let reason = String::from_utf8_lossy(&body);
                    return Ok(Err(CopyError::new(
                        "57014",
                        format!("COPY from stdin failed: {}", reason.trim_end_matches('\0')),
                    )));
                }
                // Flush and Sync: a client of the extended protocol sends Sync
                // before it has seen CopyInResponse.
                b'H' | b'S' => {}
                other => anyhow::bail!("unexpected message during COPY: {}", char::from(other)),
            }
        }
    }

    /// The one write every collection format funnels into (TD-PGWIRE-COPY-1).
    ///
    /// * Tenant-scoped: records are stamped with, and must agree with, the
    ///   connection's write tenant (an Arrow `tenant_id` column cannot forge a
    ///   different tenant).
    /// * Insert-only, like INSERT: a duplicate id within the payload, or an id
    ///   that already exists, rejects the batch instead of overwriting.
    async fn copy_insert(
        &self,
        collection: &str,
        records: Vec<ProximaRecord>,
        tenant_ctx: &TenantContext,
    ) -> Result<usize, CopyError> {
        let count = records.len();
        if count == 0 {
            return Ok(0);
        }
        let result = self
            .vector_ops
            .insert_records_only_with_tenant_context(collection, records, Some(tenant_ctx))
            .await
            .map_err(|error| CopyError::new("XX000", format!("COPY insert failed: {error}")))?;
        if result.success {
            return Ok(count);
        }
        let reason = if result.errors.is_empty() {
            "write rejected".to_string()
        } else {
            result.errors.join("; ")
        };
        let code = result.error_code.unwrap_or_default();
        let sqlstate = if code == "INSERT_CONFLICT" {
            "23505"
        } else {
            "XX000"
        };
        Err(CopyError::new(
            sqlstate,
            format!("COPY insert rejected [{code}]: {reason}"),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(sql: &str, data: &str) -> Result<Vec<Vec<Option<String>>>, &'static str> {
        CopyStatement::parse(sql)
            .and_then(|statement| statement.rows(data.as_bytes(), &[]))
            .map(|rows| rows.into_iter().map(|row| row.fields).collect())
            .map_err(|error| error.sqlstate)
    }

    fn row(fields: &[Option<&str>]) -> Vec<Option<String>> {
        fields.iter().map(|f| f.map(str::to_string)).collect()
    }

    #[test]
    fn a_copy_statement_names_its_table_columns_and_format() {
        let parse = |sql: &str| CopyStatement::parse(sql).map_err(|error| error.sqlstate);
        let format = |sql: &str| parse(sql).map(|statement| statement.format);
        for (options, expected) in [
            ("", CopyFormat::Text),
            ("WITH (HEADER true)", CopyFormat::Text),
            ("WITH (FORMAT csv, HEADER)", CopyFormat::Csv),
            ("(FORMAT 'CSV')", CopyFormat::Csv),
            ("CSV HEADER", CopyFormat::Csv),
            ("WITH (FORMAT BINARY)", CopyFormat::Binary),
            ("WITH BINARY", CopyFormat::Binary),
            ("WITH (FORMAT ARROW)", CopyFormat::Arrow),
        ] {
            let sql = format!("copy t from stdin {options}");
            assert_eq!(format(&sql), Ok(expected), "{sql}");
        }
        let quoted = parse("COPY public.\"My T\" (\"A b\", c) FROM STDIN;").unwrap();
        assert_eq!(quoted.table, "public.My T");
        assert_eq!(quoted.columns, ["A b", "c"]);
        for (sql, sqlstate) in [
            ("COPY t TO STDOUT", "0A000"),
            ("COPY t FROM '/etc/passwd'", "0A000"),
            ("COPY t FROM PROGRAM 'id'", "0A000"),
            ("COPY t FROM STDIN (FORMAT parquet)", "22023"),
            ("COPY t FROM STDIN (FREEZE)", "0A000"),
            ("COPY t FROM STDIN (ENCODING 'latin1')", "0A000"),
            ("COPY t FROM STDIN (FORMAT csv, DELIMITER '\"')", "22023"),
            ("COPY t FROM STDIN (DELIMITER 'é')", "42601"),
            ("COPY t FROM STDIN (QUOTE '#')", "0A000"),
            ("COPY t FROM STDIN (FORMAT binary, HEADER)", "0A000"),
            ("COPY t FROM STDIN (NONSENSE 1)", "42601"),
        ] {
            assert_eq!(format(sql), Err(sqlstate), "{sql}");
        }
    }

    #[test]
    fn text_rows_read_as_postgresql_reads_them() {
        let text = |data: &str| rows("COPY t FROM STDIN", data);
        assert_eq!(text(""), Ok(vec![]));
        assert_eq!(
            text("a\t\\N\t\r\nb\\\tc\t\\x41\\102\\\\\t\\\nz\n\\.\nignored"),
            Ok(vec![
                row(&[Some("a"), None, Some("")]),
                row(&[Some("b\tc"), Some("AB\\"), Some("\nz")]),
            ])
        );
        assert_eq!(text("a\tb"), Ok(vec![row(&[Some("a"), Some("b")])]));
        assert_eq!(text("a\t"), Ok(vec![row(&[Some("a"), Some("")])]));
        assert_eq!(text("a\rb\n"), Err("22P04"));
        assert_eq!(text("\\xff\n"), Err("22021"));
        assert_eq!(
            rows("COPY t FROM STDIN (DELIMITER '|', NULL '-')", "-|\\-\n"),
            Ok(vec![row(&[None, Some("-")])])
        );
    }

    #[test]
    fn csv_rows_read_as_postgresql_reads_them() {
        let csv = |data: &str| rows("COPY t FROM STDIN CSV", data);
        assert_eq!(
            csv("a,,\"\"\r\n\"x, \"\"y\"\"\",\"1\n2\",p\"q\"r\n"),
            Ok(vec![
                row(&[Some("a"), None, Some("")]),
                row(&[Some("x, \"y\""), Some("1\n2"), Some("pqr")]),
            ])
        );
        assert_eq!(csv("a,"), Ok(vec![row(&[Some("a"), None])]));
        assert_eq!(csv("a,\"b\n"), Err("22P04"));
        // Only a text payload has an end marker.
        assert_eq!(csv("a\n\\.\nb\n").map(|rows| rows.len()), Ok(3));
        assert_eq!(csv("a\rb\n"), Err("22P04"));
        assert_eq!(
            rows(
                "COPY t FROM STDIN (FORMAT csv, HEADER, QUOTE '''', ESCAPE '\\', NULL 'nil')",
                "h\n'a\\'b'\nnil\n'nil'\n"
            ),
            Ok(vec![row(&[Some("a'b")]), row(&[None]), row(&[Some("nil")])])
        );
    }

    #[test]
    fn a_copy_is_bounded_in_rows_and_a_row_in_fields() {
        let full = "a\n".repeat(MAX_COPY_ROWS);
        let read = |sql: &str, data: &str| rows(sql, data).map(|rows| rows.len());
        for sql in ["COPY t FROM STDIN", "COPY t FROM STDIN CSV"] {
            assert_eq!(read(sql, &full), Ok(MAX_COPY_ROWS), "{sql}");
            assert_eq!(read(sql, &format!("{full}a\n")), Err("54000"), "{sql}");
        }
        let header = "COPY t FROM STDIN (HEADER)";
        assert_eq!(read(header, &format!("{full}a\n")), Ok(MAX_COPY_ROWS));

        let tuple = |id: &[u8]| {
            let mut tuple = 2i16.to_be_bytes().to_vec();
            tuple.extend((id.len() as i32).to_be_bytes());
            tuple.extend(id);
            tuple.extend(0i32.to_be_bytes());
            tuple
        };
        let binary = |count: usize| {
            let mut data = b"PGCOPY\n\xff\r\n\x00".to_vec();
            data.extend([0; 8]);
            data.extend(tuple(b"v").repeat(count));
            data.extend((-1i16).to_be_bytes());
            binary_vector_records(&data)
                .map(|records| records.len())
                .map_err(|error| error.sqlstate)
        };
        assert_eq!(binary(MAX_COPY_ROWS), Ok(MAX_COPY_ROWS));
        assert_eq!(binary(MAX_COPY_ROWS + 1), Err("54000"));

        let columns = ["a".to_string(), "b".to_string()];
        for (sql, delimiter) in [("COPY t FROM STDIN", "\t"), ("COPY t FROM STDIN CSV", ",")] {
            let statement = CopyStatement::parse(sql).unwrap();
            // The line is never ended: the row is refused before its end is read.
            let wide = format!("1{delimiter}2{delimiter}3{delimiter}\r");
            let refused = statement.rows(wide.as_bytes(), &columns).unwrap_err();
            assert!(refused.message.starts_with("extra data"), "{refused:?}");
            let wide = delimiter.repeat(MAX_UNDECLARED_FIELDS);
            let refused = statement.rows(wide.as_bytes(), &[]).unwrap_err();
            assert_eq!(refused.sqlstate, "22P04");
        }
    }

    #[test]
    fn a_column_list_names_each_column_once() {
        let names = |list: &[&str]| list.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        let check = |list: &[&str], table: &[&str]| {
            bad_column_list(&names(list), &names(table), "t").map(|error| error.sqlstate)
        };
        assert_eq!(check(&["ID", "b"], &["id", "b"]), None);
        assert_eq!(check(&["A", "a"], &["A", "a"]), None);
        assert_eq!(check(&["id", "ID"], &["id"]), Some("42701"));
        assert_eq!(check(&["nope"], &["id"]), Some("42703"));
    }

    #[test]
    fn a_vector_row_that_cannot_be_read_is_an_error() {
        let read = |sql: &str, data: &str| {
            CopyStatement::parse(sql)
                .and_then(|statement| statement.vector_records(data.as_bytes()))
                .map(|records| {
                    records
                        .iter()
                        .map(|r| (r.oid.clone(), r.embeddings[0].as_fp32_slice().to_vec()))
                        .collect::<Vec<_>>()
                })
                .map_err(|error| error.sqlstate)
        };
        let one = Ok(vec![("v1".to_string(), vec![0.5, 1.0])]);
        assert_eq!(read("COPY c FROM STDIN CSV", "v1,[0.5,1]\n"), one);
        assert_eq!(read("COPY c FROM STDIN CSV", "v1,\"[0.5, 1]\"\n"), one);
        assert_eq!(
            read("COPY c FROM STDIN CSV HEADER", "id,v\nv1,0.5,1\n"),
            one
        );
        assert_eq!(read("COPY c FROM STDIN", "v1\t[0.5,1]\n"), one);
        for data in ["v1\n", "v1\tx\n", "v1\t[1,x]\n", "v1\t[]\n"] {
            assert_eq!(read("COPY c FROM STDIN", data), Err("22P02"), "{data:?}");
        }
        assert_eq!(read("COPY c FROM STDIN", "v1\t\\N\n"), Err("22P04"));
    }

    #[test]
    fn a_cut_binary_payload_is_an_error() {
        let mut data = b"PGCOPY\n\xff\r\n\x00".to_vec();
        data.extend([0; 8]);
        data.extend(2i16.to_be_bytes());
        data.extend(2i32.to_be_bytes());
        data.extend(b"v1");
        data.extend(4i32.to_be_bytes());
        data.extend(0.5f32.to_be_bytes());
        let whole = [data.as_slice(), &(-1i16).to_be_bytes()].concat();
        let records = binary_vector_records(&whole).unwrap();
        assert_eq!(records[0].oid, "v1");
        assert_eq!(records[0].embeddings[0].as_fp32_slice(), [0.5]);
        for cut in 0..whole.len() {
            assert!(binary_vector_records(&whole[..cut]).is_err(), "{cut} bytes");
        }
    }
}
