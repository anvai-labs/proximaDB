//! Catch drift in the documented query vocabulary without building the
//! planner or adding a planner dependency to the production adapter.
use std::collections::BTreeSet;

#[test]
fn documented_query_enums_match_the_host() {
    let inventory = include_str!("../PRUNING.md");
    for (source, names) in [
        (
            include_str!("../../../crates/foundation/proximadb-data-model/src/lib.rs"),
            "ProximaType ProximaValue TimeUnit VectorElement",
        ),
        (
            include_str!("../../../crates/foundation/proximadb-relational-types/src/lib.rs"),
            "Expr BinaryOp UnaryOp",
        ),
        (
            include_str!("../../../crates/query/proximadb-relational-algebra/src/lib.rs"),
            "LogicalNode JoinKind SetOpKind AggregateExpr SubqueryExpr AlgebraExpr",
        ),
        (
            include_str!("../../../crates/query/proximadb-relational-planner/src/lib.rs"),
            "PhysicalPlan ScanAccess",
        ),
    ] {
        let file = syn::parse_file(source).expect("read the host's top-level enum declarations");
        for name in names.split_whitespace() {
            let variants = file
                .items
                .iter()
                .find_map(|item| match item {
                    syn::Item::Enum(e) if e.ident == name => Some(&e.variants),
                    _ => None,
                })
                .unwrap_or_else(|| panic!("host enum moved or renamed: {name}"));
            let prefix = format!("| {name} | ");
            let rows = inventory
                .lines()
                .filter_map(|line| line.strip_prefix(&prefix))
                .collect::<Vec<_>>();
            assert_eq!(rows.len(), 1, "expected one inventory row for {name}");
            let fields = rows[0].split('|').next().unwrap().trim();
            let actual = variants
                .iter()
                .map(|v| v.ident.to_string())
                .collect::<BTreeSet<_>>();
            let documented = fields
                .split(", ")
                .map(str::to_owned)
                .collect::<BTreeSet<_>>();
            assert_eq!(
                actual, documented,
                "audit {name} changes before updating PRUNING.md"
            );
        }
    }
}

#[test]
fn disabled_inventory_replaces_the_prior_owner() {
    use super::{
        AnvaiReaderScan,
        reader::{InventoryCache, InventoryPolicy, ValidationProbe},
    };
    use arrow_schema::{DataType, Field, Schema};
    use std::sync::Arc;

    let schema = Arc::new(Schema::new(vec![Field::new(
        "score",
        DataType::Int64,
        true,
    )]));
    let on = InventoryPolicy::default();
    let off = on.with_overrides(None, Some(0), None);
    let owner = |policy| InventoryCache::from_policy(policy, ValidationProbe::default());
    let scan = AnvaiReaderScan::new(schema, 1, 1024, |_| unreachable!())
        .unwrap()
        .with_inventory_cache(&owner(on));
    assert!(scan.caches.inventory.is_some());
    let scan = scan.with_inventory_cache(&owner(off));
    assert!(scan.caches.inventory.is_none());
}
