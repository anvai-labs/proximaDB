// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! The columns of a collection that are not user fields (TD-SQLCOLL-1).
//!
//! A collection's schema lists the record itself: who owns it, when it was written, and
//! `props`, the whole metadata object. The record holds these outside its props, so a
//! lookup by column name finds nothing there, or a metadata field that has the same name.
//! This module maps them in both directions.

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
    if schema.primary_key.first() == Some(&column.name) {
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
        // A NULL written to a JSON column arrives as JSON null.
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
