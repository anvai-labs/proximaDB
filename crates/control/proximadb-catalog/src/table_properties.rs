//! Table properties owned by the system.
//!
//! A catalog entry's table properties carry, besides user settings, the record
//! of a collection (`asset.*`, `collection.*`, `vector.*`, `stats.*`, `owner`,
//! `tags`) and the name of the operator a row was created for
//! ([`CREATED_BY_PROPERTY`]). Those are written only by the system;
//! client-facing table creation (SQL DDL, the Iceberg REST catalog) must
//! never set them. [`COLLECTION_PROVENANCE_PROPERTY`] marks an entry written
//! by the collection writer, and is itself reserved.
//!
//! `tags` is reserved because a `tenant:<id>` tag is ownership, exactly as
//! `owner` is with the isolation flag (`proximadb_tenant::collection_owner`).

use std::collections::HashMap;

use crate::CatalogTableSchema;

/// Stable collection identity stored on a catalog row, including adopted DDL rows.
pub const COLLECTION_ID_PROPERTY: &str = "collection.id";

/// Set on every catalog entry the collection writer creates or updates.
pub const COLLECTION_PROVENANCE_PROPERTY: &str = "collection.provenance";
/// The only value of [`COLLECTION_PROVENANCE_PROPERTY`].
pub const COLLECTION_PROVENANCE_VALUE: &str = "collection-service";

/// Set on a SQL table's entry once the collection writer has adopted it.
pub const ADOPTED_TABLE_PROPERTY: &str = "collection.adopted_table";

/// Whether `schema` is a SQL table the collection writer adopted: every table
/// created over pgwire gets a backing collection and carries its provenance, so
/// that marker does not tell a table from a collection. Entries adopted before
/// [`ADOPTED_TABLE_PROPERTY`] have distinct table and collection ids and no
/// reserved `oid` column.
pub fn is_adopted_table(schema: &CatalogTableSchema) -> bool {
    let Some(collection_id) = schema.properties.get(COLLECTION_ID_PROPERTY) else {
        return false;
    };
    schema.properties.contains_key(ADOPTED_TABLE_PROPERTY)
        || (schema.object_id.is_some()
            && schema.object_id != collection_id.parse().ok()
            && !schema
                .columns
                .iter()
                .any(|column| column.id == 0 && column.name == "oid"))
}

/// Whether `schema` describes a collection, and not a SQL table backed by one.
pub fn is_collection(schema: &CatalogTableSchema) -> bool {
    schema
        .properties
        .contains_key(COLLECTION_PROVENANCE_PROPERTY)
        && !is_adopted_table(schema)
}

/// Names the operator on whose behalf a row was created (TD-METERDIR-1 step
/// 14). The storage listing reads it as "the operator created this row", so a
/// tenant that could set it would move its own bytes to the operator's line:
/// it is reserved, a client never sets it.
pub const CREATED_BY_PROPERTY: &str = "created_by";

/// Key prefixes reserved for system-written table properties.
pub const RESERVED_TABLE_PROPERTY_PREFIXES: &[&str] =
    &["asset.", "collection.", "graph.", "vector.", "stats."];
/// Exact keys reserved for system-written table properties.
pub const RESERVED_TABLE_PROPERTY_KEYS: &[&str] = &[
    "owner",
    "tags",
    CREATED_BY_PROPERTY,
    crate::sql_name::NAME_WITH_QUOTES_PROPERTY,
];

/// Whether `key` is a system-written table property a client may not set.
/// Compared case-insensitively.
pub fn is_reserved_table_property(key: &str) -> bool {
    let key = key.trim().to_ascii_lowercase();
    RESERVED_TABLE_PROPERTY_KEYS.contains(&key.as_str())
        || RESERVED_TABLE_PROPERTY_PREFIXES
            .iter()
            .any(|prefix| key.starts_with(prefix))
}

/// Drop the reserved (system-written) keys from a client-supplied property
/// map, keeping everything else.
///
/// The two doors differ ON PURPOSE (#2419 review round 21). SQL DDL
/// (`CREATE TABLE … WITH`, `ALTER TABLE … SET`) REFUSES a reserved key via
/// [`ensure_no_reserved_table_properties`], because its callers are ours and
/// a reserved key there is an operator mistake worth naming. The Iceberg
/// REST surface STRIPS instead: third-party engines send `owner`
/// unconditionally — Spark adds `TableCatalog.PROP_OWNER` through
/// `CatalogV2Util.withDefaultOwnership` on every `CREATE TABLE … USING
/// iceberg`, and Trino/Flink do the same — so refusing it would fail every
/// standard Iceberg create for a key the client cannot choose not to send.
/// Refusing something a caller cannot avoid is a broken door, not a closed
/// one. POLICY namespaces (`cache.*` / `compaction.*` / `probe.*`) are
/// validated on BOTH doors; only the system-owned keys are treated
/// differently.
pub fn without_reserved_table_properties(
    properties: HashMap<String, String>,
) -> HashMap<String, String> {
    properties
        .into_iter()
        .filter(|(key, _)| !is_reserved_table_property(key))
        .collect()
}

/// Refuse client-supplied table properties that include a reserved key.
pub fn ensure_no_reserved_table_properties(
    properties: &HashMap<String, String>,
) -> anyhow::Result<()> {
    let mut reserved: Vec<&str> = properties
        .keys()
        .map(String::as_str)
        .filter(|key| is_reserved_table_property(key))
        .collect();
    if reserved.is_empty() {
        return Ok(());
    }
    reserved.sort_unstable();
    anyhow::bail!(
        "table properties {} are reserved and cannot be set",
        reserved.join(", ")
    )
}

/// The properties of a row an operator-authenticated request creates through
/// the operator catalog API (TD-METERDIR-1 step 14).
///
/// Everything a client may not set is stripped with the Iceberg REST surface's
/// rule, not refused: this API converts a client-supplied schema, and the
/// request's `owner` and `tags` are ownership whoever sent them. The row then
/// names its creator in [`CREATED_BY_PROPERTY`], which replaces anything the
/// request carried under that key. The row keeps no owner: by TD-METERDIR-1
/// step 10 a row with no owner is the operator's, and an operator's identity
/// is not a tenant, which is what `owner` is read as.
pub fn properties_for_operator_create(
    properties: HashMap<String, String>,
    operator: &str,
) -> HashMap<String, String> {
    let mut properties = without_reserved_table_properties(properties);
    properties.insert(CREATED_BY_PROPERTY.to_string(), operator.to_string());
    properties
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserved_keys_are_refused_and_user_keys_pass() {
        for key in [
            "asset.kind",
            "Asset.Capability.Vector",
            "collection.id",
            COLLECTION_PROVENANCE_PROPERTY,
            "graph.id",
            "graph.metadata_json",
            "Graph.Metadata_Json",
            "vector.dimension",
            "stats.row_count",
            "owner",
            " TAGS ",
            "Created_By",
        ] {
            assert!(is_reserved_table_property(key), "{key}");
        }
        for key in ["workload_profile", "storage_layout", "engine", "comment"] {
            assert!(!is_reserved_table_property(key), "{key}");
        }
        let mut props = HashMap::new();
        props.insert("engine".to_string(), "x".to_string());
        assert!(ensure_no_reserved_table_properties(&props).is_ok());
        props.insert("collection.id".to_string(), "1".to_string());
        // The SQL door names every reserved key the request carried.
        let refused = ensure_no_reserved_table_properties(&props).unwrap_err();
        assert!(refused.to_string().contains("collection.id"), "{refused}");
        // The Iceberg surface STRIPS the same keys instead of refusing them
        // (see the helper's doc): a Spark create carrying `owner` must
        // succeed with `owner` dropped, keeping the client's own keys.
        let stripped = without_reserved_table_properties(props);
        assert_eq!(stripped.keys().collect::<Vec<_>>(), vec!["engine"]);
    }

    /// The SQL door refuses `created_by`: a tenant that could set it would
    /// move its own bytes to the operator's line in the storage listing.
    #[test]
    fn created_by_cannot_be_set_through_sql() {
        let mut props = HashMap::new();
        props.insert(CREATED_BY_PROPERTY.to_string(), "operator".to_string());
        let refused = ensure_no_reserved_table_properties(&props).unwrap_err();
        assert!(
            refused.to_string().contains(CREATED_BY_PROPERTY),
            "{refused}"
        );
        // The Iceberg door strips it.
        assert!(!without_reserved_table_properties(props).contains_key(CREATED_BY_PROPERTY));
    }

    /// TD-METERDIR-1 step 14: a row the operator catalog API creates carries
    /// no ownership, whatever the request sent, and names its creator.
    #[test]
    fn an_operator_created_row_carries_no_ownership_and_names_its_creator() {
        let properties = HashMap::from([
            ("owner".to_string(), "acme".to_string()),
            (
                "tags".to_string(),
                "tenant:acme,tenant_isolated:true".to_string(),
            ),
            ("collection.id".to_string(), "7".to_string()),
            ("workload_profile".to_string(), "analytics".to_string()),
            (CREATED_BY_PROPERTY.to_string(), "acme".to_string()),
        ]);

        let prepared = properties_for_operator_create(properties, "admin@example.com");

        let mut keys = prepared.keys().map(String::as_str).collect::<Vec<_>>();
        keys.sort_unstable();
        assert_eq!(
            keys,
            vec![CREATED_BY_PROPERTY, "workload_profile"],
            "ownership and reserved keys are dropped, the client's own keys stay"
        );
        assert_eq!(
            prepared.get(CREATED_BY_PROPERTY).map(String::as_str),
            Some("admin@example.com"),
            "the creator is the authenticated operator, never what the request said"
        );
        assert!(is_reserved_table_property(CREATED_BY_PROPERTY));
    }
}
