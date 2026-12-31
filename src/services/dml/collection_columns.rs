// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! The columns of a collection that are not user fields (TD-SQLCOLL-1).
//!
//! A collection's schema lists the record itself: who owns it, when it was written, and
//! `props`, the whole metadata object. The record holds these outside its props, so a
//! lookup by column name finds nothing there, or a metadata field that has the same name.
//! This module maps them in both directions. [`column_holding`] is the map a scan of stored
//! rows follows when it skips data by a condition on a column.

use std::collections::HashMap;

use anyhow::Result;
use proximadb_catalog::relational::{RelationalConstraintKind, RelationalConstraintViolation};
use proximadb_catalog::table_properties::is_collection;
use proximadb_catalog::{CatalogColumn, CatalogTableSchema};
use proximadb_data_model::{ProximaType, ProximaValue, TimeUnit};
use proximadb_records::conversions::json_to_proxima;
use proximadb_records::{ProximaRecord, ProximaTree, ProximaTreeNode};
use proximadb_search_types::sql_value_filter::proxima_tree_to_canonical_json;
use proximadb_tenant::{CollectionOwner, DEFAULT_TENANT, collection_entry_owner};

const PROPS: &str = "props";
/// Set by the server on every write.
const SERVER_SET: [&str; 3] = ["tenant_id", "created_at_ns", "updated_at_ns"];

/// What `column` reads in `record`, or `None` when it is an ordinary column.
///
/// A metadata field that has the name of one of these columns does not hide it. The
/// field is still inside `props`.
pub(super) fn read(
    record: &ProximaRecord,
    column: &CatalogColumn,
    schema: &CatalogTableSchema,
) -> Option<ProximaValue> {
    if !is_collection(schema) {
        return None;
    }
    let name = column.name.as_str();
    if is_the_key(name, schema) {
        return Some(ProximaValue::String(record.oid.clone()));
    }
    // The record's vector is the first vector column. Another one is a metadata field.
    if first_vector(schema).is_some_and(|first| first.name == column.name) {
        let vector = record.embeddings.first();
        return Some(vector.map_or(ProximaValue::Null, |vector| {
            ProximaValue::DenseVector(vector.values.to_fp32_owned())
        }));
    }
    if name != PROPS && !SERVER_SET.contains(&name) {
        return None;
    }
    let timestamp = |ns: i64| match ns {
        0 => ProximaValue::Null,
        ns => ProximaValue::TimestampTz(ns, TimeUnit::Nanosecond),
    };
    Some(match name {
        "tenant_id" => owner(schema).map_or(ProximaValue::Null, ProximaValue::String),
        "created_at_ns" => timestamp(record.created_at_ns),
        "updated_at_ns" => timestamp(record.updated_at_ns),
        _ => ProximaValue::Json(proxima_tree_to_canonical_json(
            &record.props,
            |key, node| !is_copied_column(record, key, node, schema),
        )),
    })
}

/// The tenant every row of the collection belongs to, as access checks read it. A row's own
/// `tenant_id` does not say: it is empty in the rows REST wrote.
fn owner(schema: &CatalogTableSchema) -> Option<String> {
    let property = |name: &str| schema.properties.get(name).map(String::as_str);
    match collection_entry_owner(property("owner"), property("tags")) {
        CollectionOwner::Tenant(tenant) => Some(tenant),
        CollectionOwner::Unattributed => Some(DEFAULT_TENANT.to_string()),
        CollectionOwner::Conflicting(_) => None,
    }
}

/// A row SQL inserted carries its key and its vector among its props as well. They are
/// columns of their own, not metadata the client wrote.
fn is_copied_column(
    record: &ProximaRecord,
    key: &str,
    node: &ProximaTreeNode,
    schema: &CatalogTableSchema,
) -> bool {
    match node {
        ProximaTreeNode::Value(ProximaValue::DenseVector(_)) => {
            schema.columns.iter().any(|column| column.name == key)
        }
        ProximaTreeNode::Value(ProximaValue::String(value)) => {
            *value == record.oid && schema.primary_key.iter().any(|column| column == key)
        }
        _ => false,
    }
}

fn is_vector(column: &CatalogColumn) -> bool {
    matches!(column.data_type, ProximaType::DenseVector { .. })
}

fn first_vector(schema: &CatalogTableSchema) -> Option<&CatalogColumn> {
    schema.columns.iter().find(|column| is_vector(column))
}

/// Whether `row` gives the record a vector of its own. Without one, a record built from the
/// row must hold no embedding: another vector column's would be read as this one.
pub(super) fn has_vector(row: &HashMap<String, ProximaValue>, schema: &CatalogTableSchema) -> bool {
    first_vector(schema).is_some_and(|column| {
        matches!(row.get(&column.name), Some(ProximaValue::DenseVector(vector)) if !vector.is_empty())
    })
}

fn refusal(message: String) -> anyhow::Error {
    RelationalConstraintViolation::new(RelationalConstraintKind::FeatureNotSupported, message)
        .into()
}

/// Whether the store may skip data by a condition on this column. Those the server sets are
/// not among the fields it filters by, and it holds no tenant for the rows REST wrote, so a
/// filter on one would skip rows that match.
pub(super) fn can_push_down(column: &CatalogColumn, schema: &CatalogTableSchema) -> bool {
    !SERVER_SET.contains(&column.name.as_str()) || !is_collection(schema)
}

/// Whether `name` is the name of the key column a table declares. SQL reads the record's id
/// for it: on a collection always; on a SQL table where the row does not carry the key among
/// its properties. A column named `id` in a table that declares no key is not one: SQL reads
/// its value from the row.
pub(super) fn is_the_key(name: &str, schema: &CatalogTableSchema) -> bool {
    schema.primary_key.first().map(String::as_str) == Some(name)
}

/// The stored column whose statistics describe what SQL reads for a column named `name` of
/// `schema`, or `None` when no stored column does: a scan must then keep every block it
/// would decide by it.
///
/// The record's id column holds the key column a table declares ([`is_the_key`]), and only
/// where the key is that one column: under a key of several columns the id holds them all
/// joined, so its statistics do not describe any one of them. Every other column is read from the row's properties, whatever it is named: `id` in a table
/// that declares no key or beside a key named otherwise, and `created_at`, which is not the
/// record's creation time. A scan that resolved a name to the record's own column by the
/// name alone skipped blocks that held matching rows (TD-FILT-ID-1). `read` and the
/// accessor of predicates in the DML service ask [`is_the_key`] for the same answer.
pub(in crate::services) fn column_holding(schema: &CatalogTableSchema, name: &str) -> Option<i32> {
    (schema.primary_key.len() == 1 && is_the_key(name, schema))
        .then_some(proximadb_block_format::col_id::OID)
}

/// Whether `name` is a column whose value is kept among the metadata fields: a declared one,
/// and the copies of the key and the vector.
fn is_kept_in_props(name: &str, schema: &CatalogTableSchema) -> bool {
    name != PROPS
        && !SERVER_SET.contains(&name)
        && schema.columns.iter().any(|column| column.name == name)
}

/// Lays `assigned` over the metadata of a collection's record. `props` replaces the fields
/// that are not columns. A column is set by its name only, so that its type, its constraints
/// and `EXCLUDED` hold for it: inside `props` it is refused.
pub(super) fn assign(
    props: &mut ProximaTree,
    assigned: impl IntoIterator<Item = (String, ProximaValue)>,
    schema: &CatalogTableSchema,
) -> Result<()> {
    let mut named = Vec::new();
    for (name, value) in assigned {
        if name == PROPS {
            let metadata = object(value)?;
            if let Some(column) = metadata.keys().find(|key| is_kept_in_props(key, schema)) {
                return Err(refusal(format!(
                    "\"{column}\" is a column of the collection: set it by name, not inside \"props\""
                )));
            }
            props.retain(|key, _| is_kept_in_props(key, schema));
            props.extend(metadata);
        } else if !SERVER_SET.contains(&name.as_str()) {
            named.push((name, ProximaTreeNode::Value(value)));
        } else if !matches!(value, ProximaValue::Null) {
            return Err(refusal(format!(
                "column \"{name}\" of a collection is set by the server"
            )));
        }
    }
    props.extend(named);
    Ok(())
}

fn object(value: ProximaValue) -> Result<ProximaTree> {
    match value {
        // A JSON `null` holds no fields either.
        ProximaValue::Null
        | ProximaValue::Json(serde_json::Value::Null)
        | ProximaValue::Jsonb(serde_json::Value::Null) => Ok(ProximaTree::new()),
        ProximaValue::Json(serde_json::Value::Object(fields))
        | ProximaValue::Jsonb(serde_json::Value::Object(fields)) => Ok(fields
            .into_iter()
            .map(|(key, value)| (key, ProximaTreeNode::Value(json_to_proxima(&value))))
            .collect()),
        _ => Err(RelationalConstraintViolation::new(
            RelationalConstraintKind::DatatypeMismatch,
            "column \"props\" of a collection takes a JSON object",
        )
        .into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only the key column a table declares is the record's id. Every other column is read
    /// from the row, whatever it is named.
    #[test]
    fn only_a_declared_key_column_is_held_by_the_record_s_id() {
        let mut table = CatalogTableSchema::new("keyless_events");
        assert_eq!(column_holding(&table, "id"), None);
        assert_eq!(column_holding(&table, "created_at"), None);
        assert_eq!(column_holding(&table, "tenant_id"), None);

        table.primary_key = vec!["id".to_string()];
        assert_eq!(
            column_holding(&table, "id"),
            Some(proximadb_block_format::col_id::OID)
        );
        assert_eq!(column_holding(&table, "created_at"), None);

        // A collection made over REST declares `oid`; a declared column `id` beside it is a
        // property.
        table.primary_key = vec!["oid".to_string()];
        assert_eq!(
            column_holding(&table, "oid"),
            Some(proximadb_block_format::col_id::OID)
        );
        assert_eq!(column_holding(&table, "id"), None);

        // Under a key of two columns the record's id is neither of them.
        table.primary_key = vec!["region".to_string(), "name".to_string()];
        assert_eq!(column_holding(&table, "region"), None);
        assert_eq!(column_holding(&table, "name"), None);
    }

    /// A scan may decide a comparison on the record's id column exactly where SQL reads the
    /// record's id for the column, for every name that could be read two ways. The row's id
    /// is `record`; a property under the asked name says `property`, except the key's, which a
    /// row carries as its id.
    #[test]
    fn the_scan_decides_on_the_record_s_id_only_where_sql_reads_it() {
        use proximadb_catalog::table_properties::{
            COLLECTION_ID_PROPERTY, COLLECTION_PROVENANCE_PROPERTY, COLLECTION_PROVENANCE_VALUE,
        };
        let made = |name: &str, key: Option<&str>, collection: bool| {
            let mut schema = CatalogTableSchema::new(name)
                .with_primary_key(key.iter().map(|key| (*key).to_string()).collect());
            if collection {
                schema.properties.insert(
                    COLLECTION_PROVENANCE_PROPERTY.into(),
                    COLLECTION_PROVENANCE_VALUE.into(),
                );
                schema
                    .properties
                    .insert(COLLECTION_ID_PROPERTY.into(), "7".into());
            }
            schema
        };
        let schemas = [
            ("a table keyed by id", made("a", Some("id"), false)),
            (
                "a table keyed by name, with a column id",
                made("b", Some("name"), false),
            ),
            ("a table with no key", made("c", None, false)),
            ("a collection keyed by oid", made("d", Some("oid"), true)),
            ("a collection keyed by id", made("e", Some("id"), true)),
        ];
        for (what, schema) in &schemas {
            let key = schema.primary_key.first().map(String::as_str);
            for name in [
                "id",
                "oid",
                "tenant_id",
                "created_at",
                "updated_at",
                "valid_from",
                "valid_to",
                "tier",
            ] {
                let column = CatalogColumn::new(0, name, ProximaType::String);
                for value in [
                    Some(if key == Some(name) {
                        "record"
                    } else {
                        "property"
                    }),
                    None,
                ] {
                    let mut record = ProximaRecord::default();
                    record.oid = "record".into();
                    if let Some(value) = value {
                        record.props.insert(
                            name.into(),
                            ProximaTreeNode::Value(ProximaValue::String(value.to_string())),
                        );
                    }
                    let read = super::super::DmlService::record_column_value_for_predicate(
                        &record, &column, schema,
                    );
                    let from_the_record = matches!(
                        read.as_deref(),
                        Some(ProximaValue::String(value)) if value == "record"
                    );
                    let held =
                        column_holding(schema, name) == Some(proximadb_block_format::col_id::OID);
                    assert_eq!(held, from_the_record, "{what}: {name}, property {value:?}");
                }
            }
        }
    }
}
