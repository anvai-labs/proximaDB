// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! The columns of a collection that are not user fields (TD-SQLCOLL-1).
//!
//! A collection's schema lists the record itself: who owns it, when it was written, and
//! `props`, the whole metadata object. The record holds these outside its props, so a
//! lookup by column name finds nothing there. This module maps them in both directions.

use anyhow::Result;
use proximadb_catalog::relational::{RelationalConstraintKind, RelationalConstraintViolation};
use proximadb_catalog::table_properties::is_collection;
use proximadb_catalog::{CatalogColumn, CatalogTableSchema};
use proximadb_data_model::{ProximaValue, TimeUnit};
use proximadb_records::conversions::json_to_proxima;
use proximadb_records::{ProximaRecord, ProximaTree, ProximaTreeNode};
use proximadb_search_types::sql_value_filter::proxima_tree_to_canonical_json;
use proximadb_tenant::{CollectionOwner, DEFAULT_TENANT, collection_entry_owner};

use super::RelationalSelectPredicateCondition;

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
    let name = column.name.as_str();
    if (name != PROPS && !SERVER_SET.contains(&name)) || !is_collection(schema) {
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

/// Refuses a condition the row filter would answer wrongly: it compares text, and neither
/// a timestamp nor a JSON object orders as its text does. Whether they are NULL it can say.
pub(super) fn check_condition(
    column: &CatalogColumn,
    condition: &RelationalSelectPredicateCondition,
    schema: &CatalogTableSchema,
) -> Result<()> {
    let name = column.name.as_str();
    if matches!(condition, RelationalSelectPredicateCondition::IsNull { .. })
        || !matches!(name, PROPS | "created_at_ns" | "updated_at_ns")
        || !is_collection(schema)
    {
        return Ok(());
    }
    Err(RelationalConstraintViolation::new(
        RelationalConstraintKind::FeatureNotSupported,
        format!("column \"{name}\" of a collection cannot be compared here"),
    )
    .into())
}

/// Lays `assigned` over the metadata of a collection's record. `props` replaces the whole
/// object; a column named beside it is laid over that.
pub(super) fn assign(
    props: &mut ProximaTree,
    assigned: impl IntoIterator<Item = (String, ProximaValue)>,
) -> Result<()> {
    let mut named = Vec::new();
    for (name, value) in assigned {
        if name == PROPS {
            *props = object(value)?;
        } else if !SERVER_SET.contains(&name.as_str()) {
            named.push((name, ProximaTreeNode::Value(value)));
        } else if !matches!(value, ProximaValue::Null) {
            return Err(RelationalConstraintViolation::new(
                RelationalConstraintKind::FeatureNotSupported,
                format!("column \"{name}\" of a collection is set by the server"),
            )
            .into());
        }
    }
    props.extend(named);
    Ok(())
}

fn object(value: ProximaValue) -> Result<ProximaTree> {
    match value {
        ProximaValue::Null => Ok(ProximaTree::new()),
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
