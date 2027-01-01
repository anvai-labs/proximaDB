//! A collection that both the record API and the background embedding writer write to,
//! and what a read answers after the latter (TD-EMBEDREAD-1).

use crate::services::DdlService;
pub(super) use crate::services::operations::vectors::fed_collection::{
    FedCollection, prop, record,
};
use crate::storage::tenant::context::TenantContext;

/// No statement runs beside anything here: the embedding writer's copy is the newest one a
/// read by key answers, and an `UPDATE` keeps it.
#[tokio::test]
async fn an_update_after_an_embedded_upsert_keeps_it() -> anyhow::Result<()> {
    let fed = FedCollection::new().await?;
    let ddl = DdlService::new(fed.catalog.clone()).with_record_store(fed.dml.record_store());
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let not_a_statement = || anyhow::anyhow!("not a statement");
    let add = parser
        .parse_ddl("ALTER TABLE t ADD COLUMN d TEXT")?
        .ok_or_else(not_a_statement)?;
    ddl.execute_scoped(add, Some("default")).await?;
    fed.upsert("a", "old").await?;
    fed.embed("a", "new").await?;

    let update = parser
        .parse_dml("UPDATE t SET d = 'x' WHERE oid = 'a'")?
        .ok_or_else(not_a_statement)?;
    let tenant = TenantContext::for_tenant_id("default");
    fed.dml.execute_scoped(update, Some(&tenant)).await?;

    let row = fed.scanned("a").await?;
    assert_eq!(prop(&row, "d").as_deref(), Some("x"));
    assert_eq!(
        prop(&row, "c").as_deref(),
        Some("new"),
        "the embedded write is there after an UPDATE of another column"
    );
    assert_eq!(prop(&fed.row("a").await?, "c").as_deref(), Some("new"));
    Ok(())
}
