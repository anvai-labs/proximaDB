#[cfg(feature = "datafusion-integration")]
use crate::datafusion::logical_lowering::engine_sql;
#[cfg(feature = "datafusion-integration")]
use crate::query::execution::arrow_rows::{
    arrow_schema_to_relational, arrow_type_to_proxima, record_batch_to_rows,
    record_batches_to_pipeline_result,
};
#[cfg(feature = "datafusion-integration")]
use crate::query::execution::engine::{ExecutionControls, RowLimitMode};
use crate::query::execution::engine::{
    ExecutionEngine, ExecutionError, ExecutionPipelineResult, ExecutionStreamResult,
    QueryExecutionContext,
};
use async_trait::async_trait;
#[cfg(feature = "datafusion-integration")]
use futures::{StreamExt, stream};
#[cfg(feature = "datafusion-integration")]
use proximadb_catalog::sql_name::{Part, SqlName};
#[cfg(feature = "datafusion-integration")]
use proximadb_relational_frontend::{FrontendError, lower_sql, refuse_for_engine_planner};
#[cfg(feature = "datafusion-integration")]
use proximadb_relational_types::{ColumnInfo, RelationalRow, RelationalSchema};
#[cfg(feature = "datafusion-integration")]
use std::collections::{HashMap, VecDeque};

/// Execution engine backed by local DataFusion.
///
/// This implementation provides high-performance analytical execution over
/// Parquet-backed tables, utilizing DataFusion's query optimizer and
/// vectorized execution engine.
pub struct DataFusionLocalEngine;

#[cfg(feature = "datafusion-integration")]
fn pinned_table_uses_exact_identifier(name: &str) -> bool {
    !name
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

/// The reference for `name`, each part spelled by `spell`.
#[cfg(feature = "datafusion-integration")]
fn reference_of(name: &str, spell: fn(&Part) -> String) -> datafusion::common::TableReference {
    use datafusion::common::TableReference;
    let parsed = SqlName::parse(name).unwrap_or_else(|_| SqlName::bare(name));
    let parsed = parsed.without_default_schema();
    let parts: Vec<String> = parsed.parts().iter().map(spell).collect();
    match parts.as_slice() {
        [table] => TableReference::bare(table.as_str()),
        [schema, table] => TableReference::partial(schema.as_str(), table.as_str()),
        [catalog, schema, table] => {
            TableReference::full(catalog.as_str(), schema.as_str(), table.as_str())
        }
        _ => TableReference::bare(name),
    }
}

/// Where DataFusion holds the table that a statement calls `name`: under that name as
/// written, so that two tables of a statement are two.
#[cfg(feature = "datafusion-integration")]
pub(crate) fn table_reference(name: &str) -> datafusion::common::TableReference {
    reference_of(name, |part| part.text.clone())
}

/// Where DataFusion's own SQL planner looks for `name`: it reads a part without quotes
/// in lower case.
#[cfg(feature = "datafusion-integration")]
pub(crate) fn planner_reference(name: &str) -> datafusion::common::TableReference {
    reference_of(name, |part| {
        if part.quoted {
            part.text.clone()
        } else {
            part.text.to_lowercase()
        }
    })
}

#[cfg(feature = "datafusion-integration")]
fn empty_pinned_tables(
    tables: &[(String, proximadb_catalog::CatalogTableSchema)],
) -> Vec<(
    String,
    std::sync::Arc<dyn datafusion::datasource::TableProvider>,
)> {
    use datafusion::{catalog::empty::EmptyTable, datasource::TableProvider};
    use std::sync::Arc;

    // Describe uses the same planner as Execute. Register catalog schemas
    // only, so describing a prepared statement cannot open external data.
    tables
        .iter()
        .map(|(name, table)| {
            let schema = arrow_schema::Schema::new(
                table
                    .columns
                    .iter()
                    .map(|column| {
                        arrow_schema::Field::new(
                            &column.name,
                            crate::datafusion::schema_inference::proxima_to_arrow_type(
                                &column.data_type,
                            ),
                            column.nullable,
                        )
                    })
                    .collect::<Vec<_>>(),
            );
            let provider: Arc<dyn TableProvider> = Arc::new(EmptyTable::new(Arc::new(schema)));
            (name.clone(), provider)
        })
        .collect()
}

/// Infer only input types. Describe will plan the typed NULL substitution
/// against the same catalog schemas, without opening storage.
#[cfg(feature = "native-sql-tiles")]
pub(crate) async fn pinned_parameters(
    sql: &str,
    tables: &[(String, proximadb_catalog::CatalogTableSchema)],
) -> Result<HashMap<String, proximadb_data_model::ProximaType>, String> {
    let types =
        crate::datafusion::native_tiles::parameter_types(sql, empty_pinned_tables(tables)).await?;
    Ok(types
        .into_iter()
        .filter_map(|(k, ty)| ty.map(|t| (k, arrow_type_to_proxima(&t))))
        .collect())
}

#[cfg(feature = "datafusion-integration")]
#[derive(Debug)]
pub(crate) struct PinnedProjection {
    pub columns: Vec<(String, proximadb_data_model::ProximaType)>,
    pub varchar: Vec<bool>,
}

#[cfg(feature = "datafusion-integration")]
pub(crate) async fn describe_pinned_projection(
    sql: &str,
    tables: Vec<(String, proximadb_catalog::CatalogTableSchema)>,
) -> Result<PinnedProjection, ExecutionError> {
    let pinned_external_tables = empty_pinned_tables(&tables);
    #[cfg(feature = "native-sql-tiles")]
    if super::native_published::current().is_some() {
        let (schema, varchar) =
            crate::datafusion::native_tiles::describe(sql, pinned_external_tables)
                .await
                .map_err(ExecutionError::Planning)?;
        return Ok(PinnedProjection {
            varchar,
            columns: schema
                .fields()
                .iter()
                .map(|field| {
                    (
                        field.name().clone(),
                        arrow_type_to_proxima(field.data_type()),
                    )
                })
                .collect(),
        });
    }
    let context = QueryExecutionContext {
        pinned_external_tables,
        allow_engine_sql_fallback: true,
        controls: crate::query::execution::engine::ExecutionControls {
            prepared_statement: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let (_, frame) = DataFusionLocalEngine
        .prepare_dataframe(sql, &context)
        .await?;
    Ok(PinnedProjection {
        varchar: Vec::new(),
        columns: frame
            .schema()
            .as_arrow()
            .fields()
            .iter()
            .map(|field| {
                (
                    field.name().clone(),
                    arrow_type_to_proxima(field.data_type()),
                )
            })
            .collect(),
    })
}

#[async_trait]
impl ExecutionEngine for DataFusionLocalEngine {
    async fn execute_sql(
        &self,
        sql: &str,
        context: QueryExecutionContext,
    ) -> Result<ExecutionPipelineResult, ExecutionError> {
        #[cfg(feature = "datafusion-integration")]
        {
            self.execute_datafusion(sql, context).await
        }
        #[cfg(not(feature = "datafusion-integration"))]
        {
            let _ = (sql, context);
            Err(ExecutionError::FeatureDisabled("datafusion-integration"))
        }
    }

    async fn execute_sql_stream(
        &self,
        sql: &str,
        context: QueryExecutionContext,
    ) -> Result<ExecutionStreamResult, ExecutionError> {
        #[cfg(feature = "datafusion-integration")]
        {
            self.execute_datafusion_stream(sql, context).await
        }
        #[cfg(not(feature = "datafusion-integration"))]
        {
            let _ = (sql, context);
            Err(ExecutionError::FeatureDisabled("datafusion-integration"))
        }
    }
}

#[cfg(feature = "datafusion-integration")]
impl DataFusionLocalEngine {
    /// Build, plan, and row-cap a DataFusion `DataFrame` for `sql`, shared by the
    /// materialized and streaming execution paths.
    ///
    /// Returns the owning `SessionContext` alongside the frame so callers keep it
    /// alive for the duration of execution. The row cap (if any) is pushed into
    /// the plan here via `df.limit`, so the executor stops early instead of
    /// materializing the whole result.
    async fn prepare_dataframe(
        &self,
        sql: &str,
        context: &QueryExecutionContext,
    ) -> Result<
        (
            datafusion::prelude::SessionContext,
            datafusion::prelude::DataFrame,
        ),
        EngineFailure,
    > {
        context.controls.check_cancelled()?;
        // F4/F6: when the route owns the vector / graph services, register the cross-modal
        // `vector_search` + `graph_traverse` UDTFs (and `timeseries_range` from the process
        // global) on this ctx so a cross-modal join resolves in the DataFusion SQL fallback.
        // TD-OLAP-4: time the SessionContext build + UDF/UDAF re-registration —
        // paid per query today, a candidate for a reusable session template.
        let session_start = std::time::Instant::now();
        // Defense-in-depth: when ABAC enforcement is active, omit ungoverned
        // cross-modal UDTFs (`documents`, `timeseries_range`, `graph_traverse`,
        // `vector_search`) from the DataFusion session so no expression subquery
        // can reach an ungoverned source.
        let ctx = if context.parquet_abac_required {
            crate::datafusion::create_session_context_governed(context.identity.clone())
        } else {
            crate::datafusion::create_session_context_with_ports(
                context.vector_ops.clone(),
                context.graph_ops.clone(),
                context.identity.clone(),
            )
        }
        .map_err(|e| ExecutionError::Context(format!("session: {e}")))?;
        crate::observability::io_trace::record_session_ms(
            session_start.elapsed().as_millis() as u64
        );

        // TD-OLAP-4: time the table-OPEN floor (LIST + HEAD + footer discovery),
        // which happens before execution and is invisible to `record_compute_ms`.
        let open_start = std::time::Instant::now();
        for (name, table) in &context.pinned_external_tables {
            ctx.register_table(
                datafusion::common::TableReference::bare(name.as_str()),
                table.clone(),
            )
            .map_err(|e| {
                ExecutionError::Context(format!("register pinned external table {name}: {e}"))
            })?;
        }
        for (name, location) in &context.parquet_tables {
            let table_key = SqlName::statement_key(name);
            let abac_policy = context.parquet_table_abac.get(&table_key);
            if context.parquet_abac_required && abac_policy.is_none() {
                return Err(ExecutionError::Context(format!(
                    "ABAC policy missing for governed Parquet table {name}"
                ))
                .into());
            }
            // TD-SHAPE-1 S5 / ADR-105 D7: when the subject is unconditionally
            // denied and the catalog Arrow schema is known, register a zero-I/O
            // EmptyExec provider immediately without opening Parquet files or
            // reading footers/WAL deltas on object storage.
            if let Some(
                crate::query::execution::engine::ParquetTableAbacPolicy::DeniedWithSchema(schema),
            ) = abac_policy
            {
                register_denied_parquet_table(
                    &ctx,
                    name,
                    context.names_differ_only_in_case,
                    schema.clone(),
                )?;
                continue;
            }
            // ADR-025 (relational cold path): a materialized table reads its cold
            // Parquet base reconciled with the authoritative post-snapshot WAL
            // delta (deletes/updates/inserts after the `MATERIALIZE` snapshot),
            // keyed by canonical oid. The merge is default-ON; a table with
            // nothing changed since its snapshot takes the empty-delta fast path
            // inside `register_merged_olap_table` (a bare Parquet read), so
            // read-mostly OLAP ratchet tables are untouched. Kill-switched or
            // ineligible tables fall through to the bare Parquet read below.
            if let Some(cfg) = &context.olap_delta
                && let Some(tbl) = cfg.tables.get(&table_key)
            {
                register_merged_olap_table(
                    &ctx,
                    name,
                    location,
                    tbl,
                    cfg.source.as_ref(),
                    context,
                    abac_policy,
                )
                .await?;
                continue;
            }
            // ADR-058 D5/§9.A: per-table footer-stats trust (default Trusted).
            // Untrusted (external/federated) ⇒ the adapter declines to answer
            // COUNT/MIN/MAX from the parquet footer and scans instead.
            let stats_trust = context
                .parquet_table_trust
                .get(name)
                .copied()
                .unwrap_or(proximadb_data_model::StatsTrust::Trusted);
            let table = crate::datafusion::open_object_store_parquet_location(
                name,
                location,
                context.identity.tenant_id.as_deref(),
                stats_trust,
            )
            .await
            .map_err(|e| {
                ExecutionError::Context(format!("open object-store parquet table {name}: {e}"))
            })?;
            // Warm the route-time shape cache for free — the footer is already
            // read, so the next route decision can classify this location's
            // fan-out / cardinality without a cold read (co-design: zero extra
            // I/O on the route path). A lazily-opened manifest table
            // (TD-SPINE-4) knows only its first footer here; its scan records
            // the stat once every footer is resolved.
            if table.footers_complete() {
                crate::query::route_cost_model::record_table_shape_stat(
                    location,
                    table.split_count() as u32,
                    table.estimated_rows(),
                );
            }
            let provider: std::sync::Arc<dyn datafusion::datasource::TableProvider> =
                match abac_policy {
                    Some(policy) => wrap_parquet_provider_with_abac(name, table, policy)?,
                    None => table,
                };
            register_in_schema(&ctx, name, context.names_differ_only_in_case, provider).map_err(
                |e| {
                    ExecutionError::Context(format!(
                        "register object-store parquet table {name}: {e}"
                    ))
                },
            )?;
        }

        // TD-USUB-2: register native (non-Parquet) relational tables so the full ANSI
        // SQL surface — CTEs, window functions, joins, subqueries — is reachable
        // regardless of physical storage format. Before this, `ctx.sql` (the fallback
        // for every shape the shared frontend declines) was reachable only when a table
        // had been manually `ALTER TABLE … MATERIALIZE`'d into Parquet.
        //
        // Rows arrive already ABAC-governed: `full_table_records` is backed by
        // `scan_table_relational`, which resolves the row filter itself. Registering
        // them therefore adds no enforcement bypass.
        if let Some(native) = context.native_tables.as_ref() {
            use proximadb_storage_common::proxima_arrow::proxima_records_to_record_batch;
            for name in native.tables.values() {
                // ADR-097 P3.1: stream the record tier when the store offers a
                // snapshot — no row cap, nothing materialized up front. The
                // snapshot runs the same identity/ABAC prelude as the scan below.
                if crate::query::execution::layer_a::layer_a_provider_enabled()
                    && let Some(snapshot) = native
                        .source
                        .layer_a_snapshot(
                            name,
                            context.identity.tenant_id.as_deref(),
                            context.identity.as_borrowed(),
                        )
                        .await
                        .map_err(|e| {
                            ExecutionError::Context(format!("native table snapshot {name}: {e}"))
                        })?
                {
                    let provider =
                        crate::query::execution::layer_a::LayerATableProvider::new(snapshot);
                    register_in_schema(
                        &ctx,
                        name.as_str(),
                        context.names_differ_only_in_case,
                        std::sync::Arc::new(provider),
                    )
                    .map_err(|e| {
                        ExecutionError::Context(format!("register native table {name}: {e}"))
                    })?;
                    tracing::debug!(
                        target: "proximadb::compute_route",
                        table = %name,
                        "registered native relational table as a streaming Layer A provider"
                    );
                    continue;
                }
                let scanned = native
                    .source
                    .full_table_records(
                        name,
                        context.identity.tenant_id.as_deref(),
                        context.identity.as_borrowed(),
                        native.row_cap,
                    )
                    .await
                    .map_err(|e| {
                        ExecutionError::Context(format!("native table scan {name}: {e}"))
                    })?;
                // `None` ⇒ the table exceeds the row cap. Leave it unregistered: planning
                // then fails with an explicit unresolved-table error, which the caller
                // surfaces. Registering a truncated scan would be a silently wrong answer.
                // In a query that also reads Parquet tables, decline with the marker so
                // the caller reports an explicit refusal to change visibility authority.
                let Some((schema, records)) = scanned else {
                    if !context.parquet_tables.is_empty() {
                        return Err(ExecutionError::Planning(format!(
                            "{}: {name}",
                            crate::query::execution::native_table_provider::MIXED_QUERY_ROW_CAP_DECLINE
                        ))
                        .into());
                    }
                    continue;
                };
                let row_count = records.len();
                let batch = proxima_records_to_record_batch(&records, &schema).map_err(|e| {
                    ExecutionError::Context(format!("native table batch {name}: {e}"))
                })?;
                let mem =
                    datafusion::datasource::MemTable::try_new(batch.schema(), vec![vec![batch]])
                        .map_err(|e| {
                            ExecutionError::Context(format!("native table memtable {name}: {e}"))
                        })?;
                register_in_schema(
                    &ctx,
                    name.as_str(),
                    context.names_differ_only_in_case,
                    std::sync::Arc::new(mem),
                )
                .map_err(|e| {
                    ExecutionError::Context(format!("register native table {name}: {e}"))
                })?;
                tracing::debug!(
                    target: "proximadb::compute_route",
                    table = %name,
                    rows = row_count,
                    "registered native relational table for DataFusion (TD-USUB-2)"
                );
            }
        }

        crate::observability::io_trace::record_open_ms(open_start.elapsed().as_millis() as u64);

        context.controls.check_cancelled()?;
        // §5 shared logical plane (P4): lower the SQL through the SAME relational
        // frontend the Volcano path uses, then lower that `LogicalNode` to a DataFusion
        // `LogicalPlan`.
        // TD-OLAP-4: time lowering + logical/physical planning (the other half of
        // the per-query floor, separate from execution).
        let plan_start = std::time::Instant::now();
        let pinned_uses_engine_sql = !context.pinned_external_tables.is_empty()
            && (context.controls.prepared_statement
                || context
                    .pinned_external_tables
                    .iter()
                    .any(|(name, _)| pinned_table_uses_exact_identifier(name)));
        let mut schemas: HashMap<String, std::sync::Arc<RelationalSchema>> = HashMap::new();
        for (name, reference) in context
            .parquet_tables
            .iter()
            .map(|(name, _)| (name, table_reference(name)))
            .chain(context.pinned_external_tables.iter().map(|(name, _)| {
                (
                    name,
                    datafusion::common::TableReference::bare(name.as_str()),
                )
            }))
        {
            let provider = ctx
                .table_provider(reference)
                .await
                .map_err(|e| ExecutionError::Context(format!("table_provider({name}): {e}")))?;

            schemas.insert(
                SqlName::statement_key(name),
                std::sync::Arc::new(relational_schema(&provider.schema())),
            );
        }

        let catalog = ParquetSchemaCatalog { schemas };

        // P4 lowering
        // The shared frontend folds table keys. Use DataFusion SQL for exact
        // pinned identifiers and to keep one planner before and after Bind
        // substitutes parameters.
        let lowered = (!pinned_uses_engine_sql).then(|| lower_sql(sql, &catalog));
        // Lowered, the statement was read whole and each `count(t.*)` checked against its own
        // FROM entry, whichever planner then builds the plan.
        let read_whole = matches!(lowered, Some(Ok(_)));
        let lowered_plan = match lowered {
            None => None,
            Some(Ok(node)) => {
                match crate::datafusion::logical_lowering::lower_logical_node(&ctx, &node).await {
                    Ok(plan) => Some(plan),
                    // The shared frontend accepted the SQL but the DataFusion
                    // logical-node lowering can't yet express it. Rather than hard
                    // failing, fall back to DataFusion's own ANSI SQL planner over
                    // the same registered Parquet tables (full ANSI coverage).
                    Err(e) if context.allow_engine_sql_fallback => {
                        tracing::debug!(
                            target: "proximadb::compute_route",
                            error = %e,
                            "shared frontend lowered but DataFusion logical-node lowering declined; using DataFusion SQL fallback"
                        );
                        None
                    }
                    Err(e) => {
                        return Err(
                            ExecutionError::Planning(format!("lower logical node: {e}")).into()
                        );
                    }
                }
            }
            // The statement's answer, which the fallback must not replace.
            Some(Err(refusal @ FrontendError::Refused { .. })) => {
                return Err(planning_refusal(refusal).into());
            }
            Some(Err(e)) if context.allow_engine_sql_fallback => {
                tracing::debug!(
                    target: "proximadb::compute_route",
                    error = %e,
                    "shared relational frontend declined SQL; using explicit DataFusion SQL fallback"
                );
                None
            }
            Some(Err(e)) => {
                return Err(ExecutionError::Planning(format!(
                    "shared relational frontend declined SQL: {e}"
                ))
                .into());
            }
        };

        if lowered_plan.is_none() && !read_whole {
            refuse_for_engine_planner(sql).map_err(planning_refusal)?;
        }

        let df = match lowered_plan {
            None if context.names_differ_only_in_case => {
                // TD-OLAP-18: the engine's own SQL planner reads a name without quotes in
                // lower case, and each table of this statement is registered once, under
                // the name the statement writes. So the statement goes to it with every
                // table name in quotes, as written. A statement this cannot be done for
                // is refused, never answered from the other table.
                let Some(quoted) = tables_quoted_as_written(sql) else {
                    return Err(ExecutionError::Planning(
                        "0A000: this query names two tables that differ only in case, which \
                         its engine cannot tell apart"
                            .into(),
                    )
                    .into());
                };
                let spellings = column_spellings(&ctx, context, &catalog.schemas).await;
                let repaired = case_repair_sql_for_datafusion(&quoted, &spellings);
                engine_sql(&ctx, &uuid_constants_as_text(&repaired))
                    .await
                    .map_err(|e| typed("sql", e))?
            }
            None if pinned_uses_engine_sql => engine_sql(&ctx, &uuid_constants_as_text(sql))
                .await
                .map_err(|e| typed("sql", e))?,
            Some(plan) => {
                tracing::debug!(
                    target: "proximadb::compute_route",
                    "DataFusion engine via shared relational frontend (P4 lowering)"
                );
                ctx.execute_logical_plan(plan)
                    .await
                    .map_err(|e| typed("execute logical plan", e))?
            }
            None => {
                tracing::debug!(
                    target: "proximadb::compute_route",
                    "DataFusion engine via DataFusion SQL frontend (fallback)"
                );
                // TD-OLAP-18: DataFusion's SQL planner folds unquoted identifiers
                // to lowercase, but the registered Parquet schemas keep their
                // declared (possibly CamelCase) field names — repair unquoted
                // references to the quoted declared spelling before planning.
                // A query mixing Parquet and native tables repairs against both
                // sets of spellings, so a native column is never rewritten to a
                // Parquet table's spelling (ADR-097 P3.1 PR 8).
                let spellings = column_spellings(&ctx, context, &catalog.schemas).await;
                let repaired = case_repair_sql_for_datafusion(sql, &spellings);
                engine_sql(&ctx, &uuid_constants_as_text(&repaired))
                    .await
                    .map_err(|e| typed("sql", e))?
            }
        };
        crate::observability::io_trace::record_plan_ms(plan_start.elapsed().as_millis() as u64);
        record_logical_plan_geometry(df.logical_plan());
        let df = cap_rows(df, &context.controls)?;

        Ok((ctx, df))
    }

    /// Execute a DataFusion query and fully materialize the result.
    ///
    /// The result is the one every caller of the engine always received: an
    /// engine failure is [`ExecutionError::Execution`] with its phase in front
    /// of its message. The typed form ([`EngineFailure`]) stays inside, for
    /// the `FROM`-less `SELECT` alone.
    async fn execute_datafusion(
        &self,
        sql: &str,
        context: QueryExecutionContext,
    ) -> Result<ExecutionPipelineResult, ExecutionError> {
        // `_ctx` is held until after collection: the frame's table providers were
        // resolved against this session.
        let (_ctx, df) = self.prepare_dataframe(sql, &context).await?;
        Self::collect_frame(df, &context.controls)
            .await
            .map_err(ExecutionError::from)
    }

    /// Collect a planned frame into rows under `controls`: the tail of the
    /// materialized OLAP path, shared with the FROM-less SELECT
    /// (`constant_select::execute`), so both convert a result and report a
    /// failure the same way. The frame's session must outlive this call.
    async fn collect_frame(
        df: datafusion::prelude::DataFrame,
        controls: &ExecutionControls,
    ) -> Result<ExecutionPipelineResult, EngineFailure> {
        let arrow_schema = df.schema().as_arrow().clone();
        let batches = df.collect().await.map_err(|e| typed("collect", e))?;
        Self::collected_rows(&arrow_schema, &batches, controls)
    }

    /// Collected batches as rows, under `controls`' row limit.
    fn collected_rows(
        arrow_schema: &arrow_schema::Schema,
        batches: &[arrow_array::RecordBatch],
        controls: &ExecutionControls,
    ) -> Result<ExecutionPipelineResult, EngineFailure> {
        controls.check_cancelled()?;
        let result = record_batches_to_pipeline_result(arrow_schema, batches);
        match controls.row_limit_mode {
            RowLimitMode::Error => result
                .enforce_row_limit(controls.max_rows)
                .map_err(EngineFailure::from),
            RowLimitMode::Truncate => Ok(result),
        }
    }

    /// Execute a DataFusion query and stream rows through the schema-bearing
    /// contract without materializing the whole result.
    ///
    /// Uses DataFusion's native `execute_stream`, converting each `RecordBatch`
    /// to rows lazily. The row cap is already pushed into the plan by
    /// `prepare_dataframe`; in `Error` mode the (n+1)th row the plan lets through
    /// is surfaced as an overflow here, matching the materialized path.
    /// Cancellation is re-checked before every pull.
    async fn execute_datafusion_stream(
        &self,
        sql: &str,
        context: QueryExecutionContext,
    ) -> Result<ExecutionStreamResult, ExecutionError> {
        let (ctx, df) = self.prepare_dataframe(sql, &context).await?;
        let arrow_schema = df.schema().as_arrow().clone();
        let schema = arrow_schema_to_relational(&arrow_schema);

        context.controls.check_cancelled()?;
        let batch_stream = df
            .execute_stream()
            .await
            .map_err(|e| ExecutionError::Execution(format!("execute_stream: {e}")))?;

        // Stream state: the session (held alive for the stream's lifetime), the
        // DataFusion batch stream, a row buffer drained from each batch, the count
        // of rows already emitted (for the Error-mode guard), and the controls.
        let rows = stream::try_unfold(
            (
                ctx,
                batch_stream,
                VecDeque::<RelationalRow>::new(),
                0usize,
                context.controls,
            ),
            |(_ctx, mut batch_stream, mut buffer, emitted, controls)| async move {
                controls.check_cancelled()?;
                // Refill the row buffer from batches until it has a row or the
                // underlying stream is exhausted.
                while buffer.is_empty() {
                    match batch_stream.next().await {
                        Some(Ok(batch)) => buffer.extend(record_batch_to_rows(&batch)),
                        Some(Err(e)) => {
                            return Err(ExecutionError::Execution(format!("scan: {e}")));
                        }
                        None => return Ok(None),
                    }
                }
                match buffer.pop_front() {
                    Some(row) => {
                        if controls.row_limit_mode == RowLimitMode::Error
                            && let Some(limit) = controls.max_rows
                            && emitted >= limit
                        {
                            return Err(ExecutionError::RowLimitExceeded {
                                limit,
                                actual: emitted + 1,
                            });
                        }
                        Ok(Some((
                            row,
                            (_ctx, batch_stream, buffer, emitted + 1, controls),
                        )))
                    }
                    None => Ok(None),
                }
            },
        )
        .boxed();

        Ok(ExecutionStreamResult { schema, rows })
    }
}

#[cfg(feature = "datafusion-integration")]
struct ParquetSchemaCatalog {
    schemas: HashMap<String, std::sync::Arc<RelationalSchema>>,
}

#[cfg(feature = "datafusion-integration")]
impl proximadb_relational_frontend::CatalogLookup for ParquetSchemaCatalog {
    fn lookup_table(&self, name: &str) -> Option<std::sync::Arc<RelationalSchema>> {
        // A pinned table is registered as this planner reads its name.
        self.schemas
            .get(&SqlName::statement_key(name))
            .or_else(|| self.schemas.get(&SqlName::folded_statement_key(name)))
            .map(std::sync::Arc::clone)
    }
}

/// `CAST('…' AS UUID)`, as Bind writes a parameter declared a uuid, as its text
/// in PostgreSQL's spelling: DataFusion has no UUID, and the published files hold
/// the text. A cast of anything but a constant is left, and refused there.
fn uuid_constants_as_text(sql: &str) -> std::borrow::Cow<'_, str> {
    use sqlparser::ast::{DataType, Expr as SqlExpr, Value, visit_expressions_mut};
    if !sql
        .as_bytes()
        .windows(4)
        .any(|word| word.eq_ignore_ascii_case(b"uuid"))
    {
        return sql.into();
    }
    let dialect = sqlparser::dialect::GenericDialect {};
    let Ok(mut statements) = sqlparser::parser::Parser::parse_sql(&dialect, sql) else {
        return sql.into();
    };
    let mut changed = false;
    let _ = visit_expressions_mut(&mut statements, |expr| {
        if let SqlExpr::Cast {
            expr: inner,
            data_type: data_type @ DataType::Uuid,
            ..
        } = expr
            && let SqlExpr::Value(constant) = inner.as_mut()
        {
            let text = match &constant.value {
                Value::Null => None,
                Value::SingleQuotedString(text) => {
                    let Some(uuid) = proximadb_data_model::parse_uuid_text(text) else {
                        return std::ops::ControlFlow::<()>::Continue(());
                    };
                    Some(proximadb_data_model::uuid_text(&uuid))
                }
                _ => return std::ops::ControlFlow::Continue(()),
            };
            changed = true;
            *data_type = DataType::Text;
            if let Some(text) = text {
                constant.value = Value::SingleQuotedString(text);
            }
        }
        std::ops::ControlFlow::Continue(())
    });
    if !changed {
        return sql.into();
    }
    statements
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
        .into()
}

/// TD-OLAP-18: repair unquoted identifier case for DataFusion's SQL planner.
///
/// The planner folds unquoted identifiers to lowercase (ANSI/PostgreSQL), but
/// resolves fields against the registered Parquet schema case-SENSITIVELY — so
/// a declared CamelCase column (`AdvEngineID`) can never be referenced without
/// quotes, whatever case the query spells it in. Rewrite every unquoted
/// identifier that case-insensitively matches exactly one declared column whose
/// declared spelling is not already all-lowercase into the QUOTED declared form
/// (`AdvEngineID` / `advengineid` → `"AdvEngineID"`). Quoted identifiers, names
/// that fold to themselves, ambiguous case-variants, and non-column identifiers
/// (e.g. query aliases) pass through untouched; if nothing needs repair the
/// original SQL string is returned byte-identical. Kill switch:
/// `PROXIMADB_IDENT_CASE_FOLD=0`.
#[cfg(feature = "datafusion-integration")]
fn case_repair_sql_for_datafusion(
    sql: &str,
    schemas: &HashMap<String, std::sync::Arc<RelationalSchema>>,
) -> String {
    use sqlparser::ast::{Expr as SqlExpr, Ident, visit_expressions_mut};
    use sqlparser::dialect::GenericDialect;
    use sqlparser::parser::Parser;
    use std::ops::ControlFlow;

    if !proximadb_relational_frontend::ident_case_fold_enabled() {
        return sql.to_string();
    }
    // folded name -> Some(unique declared spelling) | None (conflicting variants)
    let mut declared: HashMap<String, Option<String>> = HashMap::new();
    for schema in schemas.values() {
        for c in &schema.columns {
            let folded = c.name.to_ascii_lowercase();
            match declared.get_mut(&folded) {
                None => {
                    declared.insert(folded, Some(c.name.clone()));
                }
                Some(slot) => {
                    if slot.as_deref() != Some(c.name.as_str()) {
                        *slot = None;
                    }
                }
            }
        }
    }
    // All-lowercase schemas (the common native case) need no repair at all.
    if declared
        .iter()
        .all(|(folded, decl)| decl.as_deref() == Some(folded.as_str()))
    {
        return sql.to_string();
    }
    let Ok(mut statements) = Parser::parse_sql(&GenericDialect {}, sql) else {
        return sql.to_string();
    };
    let mut changed = false;
    let mut repair = |id: &mut Ident| {
        if id.quote_style.is_none()
            && let Some(Some(decl)) = declared.get(&id.value.to_ascii_lowercase())
            && decl != &decl.to_ascii_lowercase()
        {
            id.value = decl.clone();
            id.quote_style = Some('"');
            changed = true;
        }
    };
    let _ = visit_expressions_mut(&mut statements, |expr| {
        match expr {
            SqlExpr::Identifier(id) => repair(id),
            SqlExpr::CompoundIdentifier(parts) => {
                if let Some(last) = parts.last_mut() {
                    repair(last);
                }
            }
            _ => {}
        }
        ControlFlow::<()>::Continue(())
    });
    if changed {
        statements
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("; ")
    } else {
        sql.to_string()
    }
}

/// The columns of a registered table, as the shared frontend reads them.
#[cfg(feature = "datafusion-integration")]
fn relational_schema(schema: &arrow_schema::Schema) -> RelationalSchema {
    let column = |f: &arrow_schema::FieldRef| {
        ColumnInfo::new(
            f.name(),
            arrow_type_to_proxima(f.data_type()),
            f.is_nullable(),
        )
    };
    RelationalSchema::new(schema.fields().iter().map(column).collect())
}

/// The declared column names of every table of a statement, Parquet and native, by the
/// statement's key of the table.
#[cfg(feature = "datafusion-integration")]
async fn column_spellings(
    ctx: &datafusion::prelude::SessionContext,
    context: &QueryExecutionContext,
    parquet: &HashMap<String, std::sync::Arc<RelationalSchema>>,
) -> HashMap<String, std::sync::Arc<RelationalSchema>> {
    let mut spellings = parquet.clone();
    if !context.parquet_tables.is_empty()
        && let Some(native) = context.native_tables.as_ref()
    {
        for name in native.tables.values() {
            if let Ok(provider) = ctx.table_provider(table_reference(name)).await {
                spellings.insert(
                    SqlName::statement_key(name),
                    std::sync::Arc::new(relational_schema(&provider.schema())),
                );
            }
        }
    }
    spellings
}

/// `sql` with names that DataFusion's SQL planner cannot confuse. That planner reads a name
/// without quotes in lower case, so two tables whose names differ only in case are one table
/// to it. Here each table is named in quotes with its schema, as it is registered
/// ([`table_reference`]), which no name of a `WITH` can capture; a table without an alias
/// gets one that the statement does not hold; and each name in front of a column or of `.*`
/// becomes the name of the one source it stands for.
///
/// `None` when the statement cannot be read, or holds a name whose source is not certain:
/// the caller refuses the statement then.
#[cfg(feature = "datafusion-integration")]
fn tables_quoted_as_written(sql: &str) -> Option<String> {
    use sqlparser::ast::{
        AccessExpr, Expr as SqlExpr, FunctionArg, FunctionArgExpr, FunctionArguments, Ident,
        JoinConstraint, JoinOperator, ObjectName, ObjectNamePart, Query, Select, SelectItem,
        SelectItemQualifiedWildcardKind, SetExpr, Statement, TableAlias, TableFactor,
        TableWithJoins, VisitMut, VisitorMut,
    };
    use sqlparser::dialect::GenericDialect;
    use sqlparser::parser::Parser;
    use std::ops::ControlFlow;

    /// The parts of a name as written; `None` for a part that is not an identifier.
    fn parts_of(name: &ObjectName) -> Option<Vec<Part>> {
        name.0
            .iter()
            .map(|part| match part {
                ObjectNamePart::Identifier(ident) => Some(part_of(ident)),
                ObjectNamePart::Function(_) => None,
            })
            .collect()
    }

    fn part_of(ident: &Ident) -> Part {
        Part {
            text: ident.value.clone(),
            quoted: ident.quote_style.is_some(),
        }
    }

    /// `written` without the default schema.
    fn registered(written: &[Part]) -> &[Part] {
        match written {
            [schema, table] if schema.is_default_schema() => std::slice::from_ref(table),
            _ => written,
        }
    }

    /// How the planner reads a part: in lower case without quotes.
    fn read(part: &Part) -> String {
        if part.quoted {
            part.text.clone()
        } else {
            part.text.to_lowercase()
        }
    }

    fn in_quotes(text: &str) -> Ident {
        Ident::with_quote('"', text)
    }

    /// One entry of a `FROM`.
    struct Source {
        /// What the statement may call it: an alias, or the parts of a table.
        parts: Vec<Part>,
        /// Whether it is a table under its own name, which may have its schema in front.
        table: bool,
        /// What the planner calls it.
        name: String,
    }

    impl Source {
        /// Whether `asked` stands for this source: a name alone for an alias or for a table
        /// of any schema, a name with a schema for the table of that schema.
        fn is(&self, asked: &[Part], same: fn(&Part, &Part) -> bool) -> bool {
            let own = match asked {
                [_] => &self.parts[self.parts.len().saturating_sub(1)..],
                _ => &self.parts[..],
            };
            let whole = asked.len() == 1 || self.table;
            let asked = registered(asked);
            whole && own.len() == asked.len() && own.iter().zip(asked).all(|(a, b)| same(a, b))
        }
    }

    struct QueryFrame {
        /// The names its `WITH` defines, in order, as the planner reads them.
        with: Vec<String>,
        /// Queries directly inside it seen so far; the first ones are those of the `WITH`.
        inside: usize,
        /// How many names of the enclosing query's `WITH` it sees.
        sees: usize,
    }

    struct Rename<'a> {
        sql: &'a str,
        queries: Vec<QueryFrame>,
        /// The sources of each `SELECT` around the current place, innermost last.
        scopes: Vec<Vec<Source>>,
        /// The output expressions of each `SELECT` around the current place, as written.
        outputs: Vec<Vec<String>>,
        /// The aliases given here, with the tables they were given to.
        given: HashMap<String, Vec<Part>>,
        /// A name whose source is not certain was seen.
        failed: bool,
    }

    impl Rename<'_> {
        fn is_with(&self, written: &[Part]) -> bool {
            let [one] = written else { return false };
            let name = read(one);
            let mut sees = usize::MAX;
            for query in self.queries.iter().rev() {
                if query.with.iter().take(sees).any(|with| *with == name) {
                    return true;
                }
                sees = query.sees;
            }
            false
        }

        fn sources(&mut self, from: &mut [TableWithJoins], found: &mut Vec<Source>) {
            for tables in from {
                self.source(&mut tables.relation, found);
                for join in &mut tables.joins {
                    // The planner takes the shared column of a `USING` or a `NATURAL` join
                    // from one side, and does not always find it.
                    self.failed |= !matches!(
                        join.join_operator,
                        JoinOperator::CrossJoin(JoinConstraint::None)
                            | JoinOperator::Join(JoinConstraint::On(_) | JoinConstraint::None)
                            | JoinOperator::Inner(JoinConstraint::On(_) | JoinConstraint::None)
                            | JoinOperator::Left(JoinConstraint::On(_))
                            | JoinOperator::LeftOuter(JoinConstraint::On(_))
                            | JoinOperator::Right(JoinConstraint::On(_))
                            | JoinOperator::RightOuter(JoinConstraint::On(_))
                            | JoinOperator::FullOuter(JoinConstraint::On(_))
                    );
                    self.source(&mut join.relation, found);
                }
            }
        }

        /// An alias that the statement does not hold, for a source named `name`.
        fn give(&mut self, name: &str, parts: Vec<Part>) -> TableAlias {
            let given = format!("{name}#{}", self.given.len());
            self.failed |= self.sql.contains(&given);
            self.given.insert(given.clone(), parts);
            TableAlias {
                explicit: true,
                name: in_quotes(&given),
                columns: Vec::new(),
                at: None,
            }
        }

        fn source(&mut self, factor: &mut TableFactor, found: &mut Vec<Source>) {
            match factor {
                TableFactor::Table {
                    name, alias, args, ..
                } => {
                    let Some(written) = parts_of(name) else {
                        self.failed = true;
                        return;
                    };
                    let is_table = args.is_none() && !self.is_with(&written);
                    let parts = registered(&written).to_vec();
                    if is_table {
                        let schema = (parts.len() == 1).then(|| in_quotes("public"));
                        *name = ObjectName::from(
                            schema
                                .into_iter()
                                .chain(parts.iter().map(|part| in_quotes(&part.text)))
                                .collect::<Vec<_>>(),
                        );
                    }
                    if let Some(alias) = alias {
                        found.push(self.aliased(alias));
                        return;
                    }
                    let Some(last) = parts.last() else {
                        self.failed = true;
                        return;
                    };
                    if !is_table {
                        found.push(Source {
                            name: read(last),
                            parts: vec![last.clone()],
                            table: false,
                        });
                        return;
                    }
                    let given = self.give(&last.text, parts.clone());
                    found.push(self.aliased(&given));
                    *alias = Some(given);
                }
                TableFactor::NestedJoin {
                    table_with_joins,
                    alias: None,
                } => self.sources(std::slice::from_mut(table_with_joins), found),
                // Without an alias the planner would know it by the aliases inside it.
                TableFactor::Derived { alias, .. } => {
                    if alias.is_none() {
                        *alias = Some(self.give("derived", Vec::new()));
                    }
                    found.extend(alias.as_ref().map(|alias| self.aliased(alias)));
                }
                TableFactor::TableFunction { alias, .. }
                | TableFactor::Function { alias, .. }
                | TableFactor::UNNEST { alias, .. } => {
                    if let Some(alias) = alias {
                        found.push(self.aliased(alias));
                    }
                }
                // A source this does not know, or a join whose alias hides its tables.
                _ => self.failed = true,
            }
        }

        fn aliased(&self, alias: &TableAlias) -> Source {
            let part = part_of(&alias.name);
            // An alias given here: a query's own sources are read again for its SELECT.
            match self.given.get(&part.text) {
                Some(table) => Source {
                    parts: table.clone(),
                    table: true,
                    name: part.text,
                },
                None => Source {
                    name: read(&part),
                    parts: vec![part],
                    table: false,
                },
            }
        }

        fn enter(&mut self, select: Option<&mut Select>) {
            let mut found = Vec::new();
            if let Some(select) = select {
                self.sources(&mut select.from, &mut found);
            }
            // Two names that are one to the planner.
            self.failed |= (1..found.len())
                .any(|i| found[..i].iter().any(|source| source.name == found[i].name));
            self.scopes.push(found);
        }

        /// The planner's name of the source that `asked` stands for: of the innermost
        /// `SELECT` that has one, a spelling as written before one that differs in case.
        /// None, or more than one, is not certain; nor is one that differs in case while a
        /// `SELECT` around it has the spelling.
        fn name_of(&mut self, asked: &[Part]) -> Option<String> {
            let written = |a: &Part, b: &Part| a.text == b.text;
            let folded = |a: &Part, b: &Part| read(a) == read(b);
            // The `ORDER BY` of a query that is no `SELECT` has no sources to name; nor has a
            // `SELECT` without a named one, which could only mean a table of a query around it.
            self.failed |= self.scopes.last().is_none_or(Vec::is_empty);
            let mut scopes = self.scopes.iter().rev();
            while let Some(scope) = scopes.next() {
                let fitting = |same: fn(&Part, &Part) -> bool| {
                    let fits = scope.iter().filter(|source| source.is(asked, same));
                    fits.map(|source| &source.name).collect::<Vec<_>>()
                };
                let exact = fitting(written);
                let by_case = exact.is_empty();
                match (if by_case { fitting(folded) } else { exact }).as_slice() {
                    [] => {}
                    [name]
                        if !by_case
                            || !scopes.any(|outer| {
                                outer.iter().any(|source| source.is(asked, written))
                            }) =>
                    {
                        return Some((*name).clone());
                    }
                    _ => break,
                }
            }
            self.failed = true;
            None
        }
    }

    /// Whether `expr` is a column, which the planner calls after the column alone.
    fn is_column(expr: &SqlExpr) -> bool {
        match expr {
            SqlExpr::CompoundIdentifier(_) => true,
            SqlExpr::Nested(inner) => is_column(inner),
            _ => false,
        }
    }

    /// The `SELECT` a query consists of.
    fn select_of(body: &mut SetExpr) -> Option<&mut Select> {
        match body {
            SetExpr::Select(select) => Some(select),
            _ => None,
        }
    }

    /// Whether `body` holds only the forms whose names are read here.
    fn is_read(body: &SetExpr) -> bool {
        match body {
            SetExpr::Select(_) | SetExpr::Values(_) => true,
            SetExpr::Query(query) => is_read(&query.body),
            SetExpr::SetOperation { left, right, .. } => is_read(left) && is_read(right),
            _ => false,
        }
    }

    impl VisitorMut for Rename<'_> {
        type Break = ();

        fn pre_visit_query(&mut self, query: &mut Query) -> ControlFlow<()> {
            let sees = match self.queries.last_mut() {
                Some(around) => {
                    let place = around.inside;
                    around.inside += 1;
                    // A query of a `WITH` sees the names before its own.
                    if place < around.with.len() {
                        place
                    } else {
                        usize::MAX
                    }
                }
                None => usize::MAX,
            };
            let with = query.with.as_ref();
            let names: Vec<String> = with
                .iter()
                .flat_map(|with| &with.cte_tables)
                .map(|cte| read(&part_of(&cte.alias.name)))
                .collect();
            // The planner compares a name of a `WITH` with the whole text of a table's name.
            self.failed |= names.iter().any(|name| name.contains('.'));
            // It reads a `WITH RECURSIVE` name as a table where the name is not defined yet.
            self.failed |= with.is_some_and(|with| with.recursive);
            self.failed |= !is_read(&query.body)
                || !query.locks.is_empty()
                || !query.pipe_operators.is_empty();
            self.queries.push(QueryFrame {
                with: names,
                inside: 0,
                sees,
            });
            // The query's ORDER BY stands outside its SELECT and reads the same names.
            self.enter(select_of(&mut query.body));
            ControlFlow::Continue(())
        }

        fn post_visit_query(&mut self, _query: &mut Query) -> ControlFlow<()> {
            self.queries.pop();
            self.scopes.pop();
            ControlFlow::Continue(())
        }

        fn pre_visit_select(&mut self, select: &mut Select) -> ControlFlow<()> {
            let outputs = select.projection.iter().map(ToString::to_string);
            self.outputs.push(outputs.collect());
            self.enter(Some(select));
            for item in &mut select.projection {
                let SelectItem::QualifiedWildcard(kind, _) = item else {
                    continue;
                };
                match kind {
                    SelectItemQualifiedWildcardKind::ObjectName(name) => {
                        if let Some(source) = parts_of(name).and_then(|asked| self.name_of(&asked))
                        {
                            *name = ObjectName::from(vec![in_quotes(&source)]);
                        }
                    }
                    SelectItemQualifiedWildcardKind::Expr(_) => self.failed = true,
                }
            }
            ControlFlow::Continue(())
        }

        fn post_visit_select(&mut self, select: &mut Select) -> ControlFlow<()> {
            self.scopes.pop();
            // An output is called after its expression: as the statement wrote it.
            let outputs = self.outputs.pop().unwrap_or_default();
            for (item, written) in select.projection.iter_mut().zip(outputs) {
                if let SelectItem::UnnamedExpr(expr) = item
                    && !is_column(expr)
                    && expr.to_string() != written
                {
                    *item = SelectItem::ExprWithAlias {
                        expr: expr.clone(),
                        alias: in_quotes(&written),
                    };
                }
            }
            ControlFlow::Continue(())
        }

        fn pre_visit_expr(&mut self, expr: &mut SqlExpr) -> ControlFlow<()> {
            match expr {
                SqlExpr::CompoundIdentifier(idents) => {
                    if let Some((column, asked)) = idents.split_last() {
                        let asked: Vec<Part> = asked.iter().map(part_of).collect();
                        if let Some(source) = self.name_of(&asked) {
                            *idents = vec![in_quotes(&source), column.clone()];
                        }
                    }
                }
                // `t.tags[1]` holds the table's name apart from the column's.
                SqlExpr::CompoundFieldAccess { root, access_chain } => {
                    if let SqlExpr::Identifier(source) = root.as_mut()
                        && matches!(access_chain.first(), Some(AccessExpr::Dot(_)))
                        && let Some(name) = self.name_of(&[part_of(source)])
                    {
                        *source = in_quotes(&name);
                    }
                }
                SqlExpr::Function(function) => {
                    if let FunctionArguments::List(list) = &function.args {
                        self.failed |= list.args.iter().any(|arg| {
                            let (FunctionArg::Named { arg, .. }
                            | FunctionArg::ExprNamed { arg, .. }
                            | FunctionArg::Unnamed(arg)) = arg;
                            matches!(arg, FunctionArgExpr::QualifiedWildcard(_))
                        });
                    }
                }
                _ => {}
            }
            ControlFlow::Continue(())
        }
    }

    let mut statements = Parser::parse_sql(&GenericDialect {}, sql).ok()?;
    let [Statement::Query(_)] = statements.as_slice() else {
        return None;
    };
    let mut rename = Rename {
        sql,
        queries: Vec::new(),
        scopes: Vec::new(),
        outputs: Vec::new(),
        given: HashMap::new(),
        failed: false,
    };
    let _ = statements.visit(&mut rename);
    (!rename.failed).then(|| statements[0].to_string())
}

#[cfg(all(test, feature = "datafusion-integration"))]
mod tests {
    use super::*;
    use crate::query::execution::engine::{ExecutionControls, RowLimitMode};
    use arrow_array::{Float64Array, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use proximadb_data_model::{ProximaType, ProximaValue};
    use std::sync::{Arc, atomic::AtomicBool};

    fn write_grouped_parquet() -> (tempfile::TempDir, String) {
        use parquet::arrow::ArrowWriter;

        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("t.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8, false),
            Field::new("x", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["a", "a", "b"])),
                Arc::new(Float64Array::from(vec![1.0, 3.0, 10.0])),
            ],
        )
        .unwrap();
        {
            let file = std::fs::File::create(&path).unwrap();
            let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
        }
        let location = format!("file://{}", path.display());
        (tmp, location)
    }

    #[test]
    fn test_record_batches_to_pipeline_result() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("service", DataType::Utf8, false),
            Field::new("n", DataType::Int64, false),
            Field::new("avg_x", DataType::Float64, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["api", "db"])),
                Arc::new(Int64Array::from(vec![3_i64, 5])),
                Arc::new(Float64Array::from(vec![Some(1.5), None])),
            ],
        )
        .unwrap();

        let result = record_batches_to_pipeline_result(&schema, &[batch]);
        assert_eq!(result.schema.columns.len(), 3);
        assert_eq!(result.schema.columns[0].name, "service");
        assert_eq!(result.schema.columns[1].ty, ProximaType::Int64);
        assert_eq!(result.rows.len(), 2);
        assert_eq!(result.rows[0][0], ProximaValue::String("api".to_string()));
        assert_eq!(result.rows[0][1], ProximaValue::Int64(3));
        assert_eq!(result.rows[0][2], ProximaValue::Float64(1.5));
        assert_eq!(result.rows[1][2], ProximaValue::Null);
    }

    #[tokio::test]
    async fn test_datafusion_engine_executes_sql_over_parquet() {
        let (_tmp, location) = write_grouped_parquet();

        let engine = DataFusionLocalEngine;
        let context = QueryExecutionContext {
            parquet_tables: vec![("t".to_string(), location)],
            ..Default::default()
        };

        // Aggregated OLAP query
        let sql = "SELECT k, SUM(x) as total FROM t GROUP BY k ORDER BY k";
        let result = engine.execute_sql(sql, context).await.unwrap();

        assert_eq!(result.rows.len(), 2);
        assert_eq!(result.rows[0][0], ProximaValue::String("a".to_string()));
        assert_eq!(result.rows[0][1], ProximaValue::Float64(4.0));
        assert_eq!(result.rows[1][0], ProximaValue::String("b".to_string()));
        assert_eq!(result.rows[1][1], ProximaValue::Float64(10.0));
    }

    #[tokio::test]
    async fn all_set_operations_match_the_pinned_duplicate_control_on_each_planner() {
        use datafusion::datasource::MemTable;

        let schema = Arc::new(Schema::new(vec![Field::new(
            "ticket",
            DataType::Int64,
            false,
        )]));
        let partition = |ticket: i64| {
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int64Array::from(vec![ticket; 6]))],
            )
            .unwrap();
            vec![batch]
        };
        // Split equal keys across partitions so a partition-local counter cannot pass.
        let table = Arc::new(
            MemTable::try_new(
                schema.clone(),
                vec![partition(1), partition(2), partition(1), partition(2)],
            )
            .unwrap(),
        );
        let mut actual = Vec::new();
        for (prepared, fallback) in [(false, false), (true, false), (false, true)] {
            let context = QueryExecutionContext {
                pinned_external_tables: vec![("sales".into(), table.clone())],
                controls: ExecutionControls {
                    prepared_statement: prepared,
                    ..Default::default()
                },
                allow_engine_sql_fallback: fallback,
                ..Default::default()
            };
            let source = if fallback {
                "WITH s AS (SELECT ticket FROM sales) "
            } else {
                ""
            };
            let name = if fallback { "s" } else { "sales" };
            for op in ["INTERSECT ALL", "EXCEPT ALL"] {
                let sql = format!(
                    "{source}SELECT 1 AS k FROM {name} WHERE ticket > 0 {op} SELECT 1 AS other FROM {name} WHERE ticket > 1"
                );
                let (_, frame) = DataFusionLocalEngine
                    .prepare_dataframe(&sql, &context)
                    .await
                    .unwrap();
                assert_eq!(frame.schema().fields().len(), 1);
                assert_eq!(frame.schema().field(0).name(), "k");
                let batches = frame.collect().await.unwrap();
                actual.push(batches.iter().map(RecordBatch::num_rows).sum::<usize>());
            }
        }
        assert_eq!(actual, vec![12; 6]);
    }

    #[tokio::test]
    async fn all_set_operations_keep_composite_null_keys_and_left_output() {
        let engine = DataFusionLocalEngine;
        let context = QueryExecutionContext {
            allow_engine_sql_fallback: true,
            ..Default::default()
        };
        // A duplicate NULL tuple and a duplicate non-NULL tuple survive splitting
        // the matching rows. The other two keys only occur on the left.
        let cte = "WITH a(x,y) AS (VALUES (1,NULL),(1,NULL),(2,NULL),(1,2),(1,2),(1,3)), \
                       b(i,j) AS (VALUES (1,NULL),(1,2),(1,2),(1,2),(3,NULL))";
        for (op, expected) in [
            ("INTERSECT ALL", vec![(1, None), (1, Some(2)), (1, Some(2))]),
            ("EXCEPT ALL", vec![(1, None), (1, Some(3)), (2, None)]),
            ("INTERSECT", vec![(1, None), (1, Some(2))]),
            ("EXCEPT", vec![(1, Some(3)), (2, None)]),
        ] {
            let sql = format!(
                "{cte} SELECT x AS __px_occurrence_0, y FROM a {op} SELECT i, j AS __px_occurrence_1 FROM b"
            );
            let result = engine.execute_sql(&sql, context.clone()).await.unwrap();
            assert_eq!(result.schema.columns.len(), 2);
            assert_eq!(result.schema.columns[0].name, "__px_occurrence_0");
            assert_eq!(result.schema.columns[1].name, "y");
            let mut actual = result
                .rows
                .iter()
                .map(|row| match row.as_slice() {
                    [ProximaValue::Int64(x), ProximaValue::Null] => (*x, None),
                    [ProximaValue::Int64(x), ProximaValue::Int64(y)] => (*x, Some(*y)),
                    other => panic!("unexpected values {other:?}"),
                })
                .collect::<Vec<_>>();
            actual.sort_unstable();
            assert_eq!(actual, expected, "{op}");
        }
    }

    #[tokio::test]
    async fn datafusion_engine_honors_cancelled_context() {
        let flag = Arc::new(AtomicBool::new(true));
        let engine = DataFusionLocalEngine;
        let err = engine
            .execute_sql(
                "SELECT 1",
                QueryExecutionContext {
                    controls: ExecutionControls {
                        cancellation_flag: Some(flag),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .await
            .expect_err("cancelled query should not execute");

        assert!(matches!(err, ExecutionError::Cancelled));
    }

    #[tokio::test]
    async fn datafusion_engine_enforces_materialized_row_limit() {
        let (_tmp, location) = write_grouped_parquet();
        let engine = DataFusionLocalEngine;
        let err = engine
            .execute_sql(
                "SELECT k, SUM(x) as total FROM t GROUP BY k ORDER BY k",
                QueryExecutionContext {
                    parquet_tables: vec![("t".to_string(), location)],
                    controls: ExecutionControls {
                        max_rows: Some(1),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .await
            .expect_err("two grouped rows should exceed max_rows=1");

        assert!(matches!(
            err,
            ExecutionError::RowLimitExceeded {
                limit: 1,
                actual: 2
            }
        ));
    }

    #[tokio::test]
    async fn datafusion_engine_truncates_when_row_limit_mode_is_truncate() {
        let (_tmp, location) = write_grouped_parquet();
        let engine = DataFusionLocalEngine;
        let result = engine
            .execute_sql(
                "SELECT k, SUM(x) as total FROM t GROUP BY k ORDER BY k",
                QueryExecutionContext {
                    parquet_tables: vec![("t".to_string(), location)],
                    controls: ExecutionControls {
                        max_rows: Some(1),
                        row_limit_mode: RowLimitMode::Truncate,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .await
            .expect("truncate mode should return a capped result");

        assert_eq!(result.rows.len(), 1);
        assert_eq!(result.rows[0][0], ProximaValue::String("a".to_string()));
    }

    #[test]
    fn datafusion_engine_streams_sql_over_parquet() {
        crate::query::execution::test_runtime::run_with_timeout(30, async {
            use futures::TryStreamExt;
            let (_tmp, location) = write_grouped_parquet();
            let engine = DataFusionLocalEngine;
            let stream_result = engine
                .execute_sql_stream(
                    "SELECT k, SUM(x) as total FROM t GROUP BY k ORDER BY k",
                    QueryExecutionContext {
                        parquet_tables: vec![("t".to_string(), location)],
                        ..Default::default()
                    },
                )
                .await
                .expect("stream should execute");

            // Schema is available before draining any row.
            assert_eq!(stream_result.schema.columns[0].name, "k");
            let rows = stream_result
                .rows
                .try_collect::<Vec<_>>()
                .await
                .expect("stream rows should be ok");
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0][0], ProximaValue::String("a".to_string()));
            assert_eq!(rows[0][1], ProximaValue::Float64(4.0));
            assert_eq!(rows[1][0], ProximaValue::String("b".to_string()));
        });
    }

    #[test]
    fn datafusion_engine_stream_truncates_without_error() {
        crate::query::execution::test_runtime::run_with_timeout(30, async {
            use futures::TryStreamExt;
            let (_tmp, location) = write_grouped_parquet();
            let engine = DataFusionLocalEngine;
            let stream_result = engine
                .execute_sql_stream(
                    "SELECT k, SUM(x) as total FROM t GROUP BY k ORDER BY k",
                    QueryExecutionContext {
                        parquet_tables: vec![("t".to_string(), location)],
                        controls: ExecutionControls {
                            max_rows: Some(1),
                            row_limit_mode: RowLimitMode::Truncate,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                )
                .await
                .expect("stream should execute");

            let rows = stream_result
                .rows
                .try_collect::<Vec<_>>()
                .await
                .expect("truncate mode streams the capped rows without error");
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0][0], ProximaValue::String("a".to_string()));
        });
    }

    #[test]
    fn datafusion_engine_stream_errors_on_overflow() {
        crate::query::execution::test_runtime::run_with_timeout(30, async {
            use futures::TryStreamExt;
            let (_tmp, location) = write_grouped_parquet();
            let engine = DataFusionLocalEngine;
            let stream_result = engine
                .execute_sql_stream(
                    "SELECT k, SUM(x) as total FROM t GROUP BY k ORDER BY k",
                    QueryExecutionContext {
                        parquet_tables: vec![("t".to_string(), location)],
                        controls: ExecutionControls {
                            max_rows: Some(1),
                            row_limit_mode: RowLimitMode::Error,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                )
                .await
                .expect("stream opens; the overflow surfaces while draining");

            let err = stream_result
                .rows
                .try_collect::<Vec<_>>()
                .await
                .expect_err("draining should hit the row-limit overflow");
            assert!(matches!(
                err,
                ExecutionError::RowLimitExceeded {
                    limit: 1,
                    actual: 2
                }
            ));
        });
    }

    fn write_abac_employees_parquet() -> (tempfile::TempDir, String) {
        use parquet::arrow::ArrowWriter;

        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("emp.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("dept", DataType::Utf8, true),
            Field::new("salary", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1_i64, 2, 3, 4])),
                Arc::new(StringArray::from(vec![
                    Some("eng"),
                    Some("hr"),
                    Some("eng"),
                    None,
                ])),
                Arc::new(Int64Array::from(vec![100_i64, 200, 300, 400])),
            ],
        )
        .unwrap();
        {
            let file = std::fs::File::create(&path).unwrap();
            let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
        }
        (tmp, format!("file://{}", path.display()))
    }

    #[tokio::test]
    async fn datafusion_engine_enforces_abac_over_real_parquet_file() {
        use crate::query::execution::engine::ParquetTableAbacPolicy;
        use proximadb_filter_expression::{ComparisonOperator, FilterExpression};

        let (_tmp, location) = write_abac_employees_parquet();
        let engine = DataFusionLocalEngine;
        let policy = ParquetTableAbacPolicy::Restricted(FilterExpression::Comparison {
            field: "dept".to_string(),
            operator: ComparisonOperator::Equals,
            value: serde_json::json!("eng"),
        });

        let make_ctx = || QueryExecutionContext {
            parquet_tables: vec![("emp".to_string(), location.clone())],
            parquet_abac_required: true,
            parquet_table_abac: HashMap::from([("emp".to_string(), policy.clone())]),
            allow_engine_sql_fallback: true,
            ..Default::default()
        };

        // Positive: sees only eng rows.
        let res = engine
            .execute_sql("SELECT id, dept FROM emp ORDER BY id", make_ctx())
            .await
            .unwrap();
        assert_eq!(res.rows.len(), 2);
        assert_eq!(res.rows[0][0], ProximaValue::Int64(1));
        assert_eq!(res.rows[1][0], ProximaValue::Int64(3));

        // Negative: OR 1=1 bypass attempt cannot expose unauthorized rows.
        let bypass = engine
            .execute_sql(
                "SELECT id FROM emp WHERE dept = 'hr' OR 1 = 1 ORDER BY id",
                make_ctx(),
            )
            .await
            .unwrap();
        assert_eq!(bypass.rows.len(), 2);
        assert_eq!(bypass.rows[0][0], ProximaValue::Int64(1));
        assert_eq!(bypass.rows[1][0], ProximaValue::Int64(3));

        // Omitted ABAC column + LIMIT + aggregates (footer stats must NOT leak 4 rows).
        let agg = engine
            .execute_sql("SELECT COUNT(*), SUM(salary) FROM emp", make_ctx())
            .await
            .unwrap();
        assert_eq!(agg.rows[0][0], ProximaValue::Int64(2));
        assert_eq!(agg.rows[0][1], ProximaValue::Int64(400));

        let lim = engine
            .execute_sql("SELECT id FROM emp ORDER BY id LIMIT 2", make_ctx())
            .await
            .unwrap();
        assert_eq!(lim.rows.len(), 2);
        assert_eq!(lim.rows[0][0], ProximaValue::Int64(1));
        assert_eq!(lim.rows[1][0], ProximaValue::Int64(3));
    }

    #[tokio::test]
    async fn datafusion_engine_abac_missing_policy_and_unlowerable_fail_closed() {
        use crate::query::execution::engine::ParquetTableAbacPolicy;
        use proximadb_filter_expression::{ComparisonOperator, FilterExpression};

        let (_tmp, location) = write_abac_employees_parquet();
        let engine = DataFusionLocalEngine;

        // Missing policy when `parquet_abac_required` is true must fail closed.
        let missing = engine
            .execute_sql(
                "SELECT id FROM emp",
                QueryExecutionContext {
                    parquet_tables: vec![("emp".to_string(), location.clone())],
                    parquet_abac_required: true,
                    parquet_table_abac: HashMap::new(),
                    ..Default::default()
                },
            )
            .await
            .expect_err("missing ABAC policy must fail closed");
        assert!(matches!(missing, ExecutionError::Context(_)));

        // Un-lowerable Regex ABAC predicate must decline with the canonical marker.
        let regex_policy = ParquetTableAbacPolicy::Restricted(FilterExpression::Comparison {
            field: "dept".to_string(),
            operator: ComparisonOperator::Regex,
            value: serde_json::json!("^eng"),
        });
        let unlowerable = engine
            .execute_sql(
                "SELECT id FROM emp",
                QueryExecutionContext {
                    parquet_tables: vec![("emp".to_string(), location)],
                    parquet_abac_required: true,
                    parquet_table_abac: HashMap::from([("emp".to_string(), regex_policy)]),
                    ..Default::default()
                },
            )
            .await
            .expect_err("un-lowerable ABAC predicate must fail closed");
        assert!(matches!(unlowerable, ExecutionError::Planning(_)));
        assert!(
            unlowerable
                .to_string()
                .contains(crate::datafusion::engine_adapters::ABAC_PARQUET_DECLINE_MARKER),
            "unexpected error: {unlowerable}"
        );
    }

    #[tokio::test]
    async fn datafusion_engine_governed_session_omits_cross_modal_udtfs() {
        use crate::query::execution::engine::ParquetTableAbacPolicy;

        let (_tmp, location) = write_abac_employees_parquet();
        let engine = DataFusionLocalEngine;

        let governed_ctx = || QueryExecutionContext {
            parquet_tables: vec![("emp".to_string(), location.clone())],
            parquet_abac_required: true,
            parquet_table_abac: HashMap::from([(
                "emp".to_string(),
                ParquetTableAbacPolicy::Unrestricted,
            )]),
            allow_engine_sql_fallback: true,
            ..Default::default()
        };

        // None of the cross-modal UDTFs may be callable on a governed DataFusion session,
        // neither directly nor inside an expression subquery.
        for sql in [
            "SELECT * FROM documents('secret_docs')",
            "SELECT * FROM timeseries_range('m', 0, 10)",
            "SELECT * FROM graph_traverse('g', 'root', 'edge', 2)",
            "SELECT * FROM vector_search('c', '[1.0]', 5)",
            "SELECT COUNT(*), MAX((SELECT id FROM documents('secret_docs') LIMIT 1)) FROM emp",
        ] {
            let err = engine
                .execute_sql(sql, governed_ctx())
                .await
                .expect_err("governed DataFusion session must NOT expose cross-modal UDTFs");
            assert!(
                matches!(
                    err,
                    ExecutionError::Execution(_) | ExecutionError::Planning(_)
                ),
                "sql='{sql}': unexpected error variant: {err:?}"
            );
        }
    }

    /// Every caller of the engine but the `FROM`-less `SELECT` gets what it
    /// always got for an engine failure: `ExecutionError::Execution`, the
    /// phase in front of the engine's message, and no cause behind it — on the
    /// execution trait, on its stream (starting it and pulling it), and on the
    /// pinned-table description. The typed failure stays inside the module.
    ///
    /// Fails without the conversion at the first `matches!`.
    #[tokio::test]
    async fn an_engine_failure_reaches_every_caller_but_the_from_less_select_as_text() {
        let engine = DataFusionLocalEngine;
        let context = || QueryExecutionContext {
            allow_engine_sql_fallback: true,
            ..Default::default()
        };
        let missing = "SELECT * FROM nosuch_table_r6";
        let no_table =
            "sql: Error during planning: table 'datafusion.public.nosuch_table_r6' not found";

        let error = engine
            .execute_sql(missing, context())
            .await
            .expect_err("no such table");
        assert!(matches!(error, ExecutionError::Execution(_)), "{error:?}");
        assert_eq!(
            error.to_string(),
            format!("query execution error: {no_table}")
        );
        assert!(
            std::error::Error::source(&error).is_none(),
            "no cause behind the text: {error:?}"
        );

        let error = engine
            .execute_sql("SELECT 1/0", context())
            .await
            .expect_err("division by zero");
        assert!(matches!(error, ExecutionError::Execution(_)), "{error:?}");
        assert_eq!(
            error.to_string(),
            "query execution error: collect: Arrow error: Divide by zero error"
        );

        // The stream result has no `Debug`, so the error is matched, not
        // unwrapped with `expect_err`.
        let error = match engine.execute_sql_stream(missing, context()).await {
            Err(error) => error,
            Ok(_) => panic!("no such table: the stream must not start"),
        };
        assert!(matches!(error, ExecutionError::Execution(_)), "{error:?}");
        assert_eq!(
            error.to_string(),
            format!("query execution error: {no_table}")
        );

        // A failure that surfaces while the stream is pulled.
        let streamed = engine
            .execute_sql_stream("SELECT 1/0", context())
            .await
            .expect("the stream starts");
        let mut rows = streamed.rows;
        let error = match futures::StreamExt::next(&mut rows).await {
            Some(Err(error)) => error,
            Some(Ok(_)) => panic!("the first pulled item was a row, not the failure"),
            None => panic!("the stream ended before the failure surfaced"),
        };
        assert!(matches!(error, ExecutionError::Execution(_)), "{error:?}");
        assert_eq!(
            error.to_string(),
            "query execution error: scan: Arrow error: Divide by zero error"
        );

        let error = describe_pinned_projection(missing, Vec::new())
            .await
            .expect_err("no such table");
        assert!(matches!(error, ExecutionError::Execution(_)), "{error:?}");
        assert_eq!(
            error.to_string(),
            format!("query execution error: {no_table}")
        );
    }
}

// Helpers copied from relational_pipeline.rs or shared utilities

/// ADR-025 relational cold-path read-merge. Registers `name` as an in-memory
/// table whose rows are the materialized Parquet base reconciled with the
/// authoritative post-snapshot WAL delta: base rows whose canonical oid (the PK
/// value, recomputed from the base PK column) changed since `snapshot_lsn` are
/// dropped, and the current live row for every changed oid is appended. The
/// suppress-set is a rebuildable projection of the canonical WAL (ADR-020), so no
/// new durable state is introduced. MemTable-backed (whole base in memory) —
/// acceptable for the opt-in foundation; a streaming provider is future work.
/// TD-EXEC-2 Slice-3 follow-up: measured plan geometry for the DataFusion
/// route. `plan_instrumented` (the native-planner seam) never runs here, which
/// left the estimate-vs-measured calibration audit dark on the dominant OLAP
/// route — the geometry ledger fields were always zero for DataFusion-served
/// queries (measured: 0/170 rows with `plan_depth > 0` on the 2026-07-13
/// DataFusion sweep). Measure the served LOGICAL plan — the apples-to-apples
/// equivalent of the native Volcano physical plan (same semantic operator
/// vocabulary; the DataFusion *physical* plan would inflate depth/fan-out with
/// repartition/coalesce nodes the AST estimator never models) — and emit the
/// same neutral io_trace scalars the native seam emits.
#[cfg(feature = "datafusion-integration")]
fn record_logical_plan_geometry(plan: &datafusion::logical_expr::LogicalPlan) {
    let (depth, nodes, leaves, fanout, blocking, ops) = measure_logical_geometry(plan);
    let ops_ref: Vec<(&str, u64)> = ops.iter().map(|(k, v)| (*k, *v)).collect();
    crate::observability::io_trace::record_plan_geometry(
        depth, nodes, leaves, fanout, blocking, &ops_ref,
    );
}

/// Iterative geometry walk over a DataFusion `LogicalPlan` — never recursion,
/// per TD-EXEC-2 (a recursive walk would overflow on the deep plan it is
/// measuring). Op labels use the native `plan_geometry::OpKind` vocabulary so
/// per-op ledger analysis reads across engines, and *blocking* counts exactly
/// the ops `OpKind::is_blocking` counts (join + sort + aggregate) so the
/// geometry bands stay comparable — `window` is labeled but deliberately not
/// counted as blocking (the native vocabulary has no window op).
#[allow(clippy::type_complexity)]
#[cfg(feature = "datafusion-integration")]
fn measure_logical_geometry(
    plan: &datafusion::logical_expr::LogicalPlan,
) -> (u64, u64, u64, u64, u64, Vec<(&'static str, u64)>) {
    let (depth, nodes, leaves, fanout, blocking, ops) = measure_logical_geometry_inner(plan);
    (
        depth,
        nodes,
        leaves,
        fanout,
        blocking,
        ops.into_iter().collect(),
    )
}

#[allow(clippy::type_complexity)]
#[cfg(feature = "datafusion-integration")]
fn measure_logical_geometry_inner(
    plan: &datafusion::logical_expr::LogicalPlan,
) -> (
    u64,
    u64,
    u64,
    u64,
    u64,
    std::collections::BTreeMap<&'static str, u64>,
) {
    use datafusion::logical_expr::{Expr as DfExpr, LogicalPlan as Lp};
    use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
    let mut max_depth = 0u64;
    let mut nodes = 0u64;
    let mut leaves = 0u64;
    let mut max_fanout = 0u64;
    let mut blocking = 0u64;
    let mut ops: std::collections::BTreeMap<&'static str, u64> = std::collections::BTreeMap::new();
    // Expression-embedded subquery plans (scalar / EXISTS / IN) with the depth
    // of the node that carries them. They are NOT tree inputs — `inputs()`
    // never yields them — so a plain child walk under-measures exactly the
    // shapes the estimator counts as hoisted branches (observed: Q4/Q17/Q20/
    // Q22/q32 audited as estimator over-estimates until this walk landed).
    let mut sub_plans: Vec<(std::sync::Arc<Lp>, u64)> = Vec::new();
    let mut work: Vec<(&Lp, u64)> = vec![(plan, 1)];
    while let Some((node, depth)) = work.pop() {
        nodes += 1;
        max_depth = max_depth.max(depth);
        let (label, is_blocking) = match node {
            Lp::TableScan(_) => ("scan", false),
            Lp::Filter(_) => ("filter", false),
            Lp::Projection(_) => ("project", false),
            Lp::Aggregate(_) => ("aggregate", true),
            Lp::Sort(_) => ("sort", true),
            Lp::Join(_) => ("join", true),
            Lp::Limit(_) => ("limit", false),
            Lp::Distinct(_) => ("distinct", false),
            Lp::Union(_) => ("union", false),
            Lp::Values(_) | Lp::EmptyRelation(_) => ("values", false),
            Lp::Window(_) => ("window", false),
            _ => ("other", false),
        };
        *ops.entry(label).or_insert(0) += 1;
        if is_blocking {
            blocking += 1;
        }
        for expr in node.expressions() {
            let _ = expr.apply(|e| {
                match e {
                    DfExpr::ScalarSubquery(sq) => {
                        sub_plans.push((std::sync::Arc::clone(&sq.subquery), depth));
                    }
                    DfExpr::Exists(ex) => {
                        sub_plans.push((std::sync::Arc::clone(&ex.subquery.subquery), depth));
                    }
                    DfExpr::InSubquery(is) => {
                        sub_plans.push((std::sync::Arc::clone(&is.subquery.subquery), depth));
                    }
                    _ => {}
                }
                Ok(TreeNodeRecursion::Continue)
            });
        }
        let inputs = node.inputs();
        max_fanout = max_fanout.max(inputs.len() as u64);
        if inputs.is_empty() {
            leaves += 1;
        }
        for child in inputs {
            work.push((child, depth + 1));
        }
    }
    // Fold each subquery branch: its ops are real work, its deepest path may
    // exceed the outer chain, and decorrelation lowers the branch to a join —
    // count that breaker so the measurement matches what executes (and the
    // estimator's hoisted-branch semantics). Function-level recursion here is
    // bounded by SQL subquery NESTING, which sqlparser's recursion limit caps
    // at parse time — unlike chain depth, it cannot be adversarially deep.
    for (sub, parent_depth) in sub_plans {
        let (sd, sn, sl, sf, sb, sops) = measure_logical_geometry_inner(&sub);
        max_depth = max_depth.max(parent_depth + 1 + sd);
        nodes += sn;
        leaves += sl;
        max_fanout = max_fanout.max(sf);
        blocking += sb + 1; // the decorrelated join
        for (k, v) in sops {
            *ops.entry(k).or_insert(0) += v;
        }
    }
    (max_depth, nodes, leaves, max_fanout, blocking, ops)
}

/// Whether a deletion-vector base may serve a NON-EMPTY WAL delta through the
/// merge: only when the base was opened at exactly the metadata version the
/// catalog layout records for its publication. Only ProximaDB's own publishers
/// write that recorded version (MATERIALIZE's flip, `advance_snapshot_lsn`,
/// the live-delete flip), each recording a base complete apart from the delta
/// at its snapshot LSN, with every vector backed by a WAL-durable death — so
/// the merge (base minus vectors, minus every changed oid, plus the current
/// rows of the changed oids) is exact. Anything else refuses: an external DV
/// commit or a crash-gap orphan (the latest version moved past the recorded
/// one), a listed or cached open (no proven version), or no recorded version.
/// Metadata versions only grow, so a publication racing this read makes the
/// opened version NEWER than the recorded one — a refusal, never a wrong row.
#[cfg(feature = "datafusion-integration")]
fn dv_base_is_ordered(opened: Option<u64>, recorded: Option<u64>, enabled: bool) -> bool {
    enabled && opened.is_some() && opened == recorded
}

/// `PROXIMADB_OLAP_ORDERED_DV_BASE` (default ON): `0`/`off` restores the
/// unconditional refusal of a deletion-vector base with a non-empty delta.
#[cfg(feature = "datafusion-integration")]
fn ordered_dv_base_enabled() -> bool {
    crate::services::storage_format::default_on_gate("PROXIMADB_OLAP_ORDERED_DV_BASE", 1).is_some()
}

#[cfg(feature = "datafusion-integration")]
fn register_denied_parquet_table(
    ctx: &datafusion::prelude::SessionContext,
    name: &str,
    names_differ_only_in_case: bool,
    schema: arrow_schema::SchemaRef,
) -> Result<(), ExecutionError> {
    let provider =
        crate::datafusion::engine_adapters::AbacTableProvider::denied_with_schema(schema);
    register_in_schema(ctx, name, names_differ_only_in_case, provider).map_err(|e| {
        ExecutionError::Context(format!("register denied parquet table {name}: {e}"))
    })?;
    Ok(())
}

#[cfg(feature = "datafusion-integration")]
fn wrap_parquet_provider_with_abac(
    name: &str,
    provider: std::sync::Arc<dyn datafusion::datasource::TableProvider>,
    policy: &crate::query::execution::engine::ParquetTableAbacPolicy,
) -> Result<std::sync::Arc<dyn datafusion::datasource::TableProvider>, ExecutionError> {
    crate::datafusion::engine_adapters::AbacTableProvider::wrap(provider, policy).map_err(|e| {
        let msg = format!("abac wrap parquet table {name}: {e}");
        if msg.contains(crate::datafusion::engine_adapters::ABAC_PARQUET_DECLINE_MARKER) {
            ExecutionError::Planning(msg)
        } else {
            ExecutionError::Context(msg)
        }
    })
}

/// Register a table under the name a statement writes, and where the engine's own SQL
/// planner looks for it. `shop.orders` needs the schema `shop` in this query's own
/// catalog, which starts with the default one only. A reference that is taken already
/// holds the same table: [`QueryExecutionContext::names_differ_only_in_case`] says when
/// the planner's reference would not, and then it is left out.
#[cfg(feature = "datafusion-integration")]
fn register_in_schema(
    ctx: &datafusion::prelude::SessionContext,
    name: &str,
    names_differ_only_in_case: bool,
    provider: std::sync::Arc<dyn datafusion::datasource::TableProvider>,
) -> datafusion::error::Result<()> {
    let planner = (!names_differ_only_in_case).then(|| planner_reference(name));
    for reference in std::iter::once(table_reference(name)).chain(planner) {
        if let (Some(schema), Some(catalog)) = (
            reference.schema(),
            ctx.catalog(&ctx.state().config().options().catalog.default_catalog),
        ) && catalog.schema(schema).is_none()
        {
            catalog.register_schema(
                schema,
                std::sync::Arc::new(datafusion::catalog::MemorySchemaProvider::new()),
            )?;
        }
        if !ctx.table_exist(reference.clone())? {
            ctx.register_table(reference, provider.clone())?;
        }
    }
    Ok(())
}

#[cfg(feature = "datafusion-integration")]
async fn register_merged_olap_table(
    ctx: &datafusion::prelude::SessionContext,
    name: &str,
    location: &str,
    table: &crate::query::execution::olap_delta_merge::OlapDeltaTable,
    source: &dyn crate::query::execution::olap_delta_merge::OlapDeltaSource,
    context: &QueryExecutionContext,
    abac_policy: Option<&crate::query::execution::engine::ParquetTableAbacPolicy>,
) -> Result<(), ExecutionError> {
    let tenant = context.identity.tenant_id.as_deref();
    let register =
        |provider| register_in_schema(ctx, name, context.names_differ_only_in_case, provider);
    use crate::query::execution::engine::ParquetTableAbacPolicy;
    use datafusion::arrow::record_batch::RecordBatch;
    use proximadb_storage_common::proxima_arrow::proxima_records_to_record_batch;
    use std::collections::HashSet;
    use std::sync::Arc;

    // 0. Denied subject: never read WAL delta or row groups; expose only schema
    //    wrapped in a zero-row EmptyExec provider.
    if let Some(ParquetTableAbacPolicy::DeniedWithSchema(schema)) = abac_policy {
        return register_denied_parquet_table(
            ctx,
            name,
            context.names_differ_only_in_case,
            schema.clone(),
        );
    }
    if let Some(policy @ ParquetTableAbacPolicy::Denied) = abac_policy {
        let base = crate::datafusion::open_object_store_parquet_location(
            name,
            location,
            tenant,
            proximadb_data_model::StatsTrust::Trusted,
        )
        .await
        .map_err(|e| ExecutionError::Context(format!("olap-merge denied base open {name}: {e}")))?;
        let provider = wrap_parquet_provider_with_abac(name, base, policy)?;
        register(provider).map_err(|e| {
            ExecutionError::Context(format!("olap-merge denied register {name}: {e}"))
        })?;
        return Ok(());
    }

    // 1. Suppress-set = oids changed since the snapshot (tenant-scoped WAL feed).
    //    Computed first and cheaply: if NOTHING changed since the snapshot, the
    //    cold base is already current — register it bare (full Parquet pushdown,
    //    no MemTable, no base read). Correctness-neutral fast path for the common
    //    OLAP case (read-mostly tables).
    let changed = source
        .changed_oids_since(name, table.snapshot_lsn, tenant)
        .await
        .map_err(|e| ExecutionError::Context(format!("olap-merge delta {name}: {e}")))?;
    if changed.is_empty() {
        let base = crate::datafusion::open_object_store_parquet_location(
            name,
            location,
            tenant,
            proximadb_data_model::StatsTrust::Trusted,
        )
        .await
        .map_err(|e| ExecutionError::Context(format!("olap-merge bare open {name}: {e}")))?;
        let provider: Arc<dyn datafusion::datasource::TableProvider> = match abac_policy {
            Some(policy) => wrap_parquet_provider_with_abac(name, base, policy)?,
            None => base,
        };
        register(provider).map_err(|e| {
            ExecutionError::Context(format!("olap-merge bare register {name}: {e}"))
        })?;
        return Ok(());
    }

    // 2. The cold Parquet base, opened but not registered: the merge wraps it.
    let base = crate::datafusion::open_object_store_parquet_location(
        name,
        location,
        tenant,
        proximadb_data_model::StatsTrust::Trusted,
    )
    .await
    .map_err(|e| ExecutionError::Context(format!("olap-merge base open {name}: {e}")))?;
    // The catalog WAL boundary does not order an independently published DV
    // snapshot: appending native rows could resurrect records that snapshot
    // deleted. Such a base is refused. A base that IS our recorded publication
    // (see `dv_base_is_ordered`) is complete apart from the delta at the
    // recorded LSN, its vectors ordered against the WAL — the merge below is
    // exact over it, so it is served.
    if base.has_deletion_vectors()
        && !dv_base_is_ordered(
            base.snapshot_version(),
            table.recorded_metadata_version,
            ordered_dv_base_enabled(),
        )
    {
        return Err(ExecutionError::Context(format!(
            "olap-merge {name}: nonempty WAL delta cannot be ordered against a deletion-vector snapshot"
        )));
    }
    let base_schema = datafusion::datasource::TableProvider::schema(base.as_ref());

    // 3. The current live rows for the changed oids, encoded with the same
    //    catalog schema the base was written with and normalized onto the base
    //    schema. (TTL on the base is eventual-until-rematerialize — the snapshot
    //    carries no valid_to_ns, a documented first-cut limitation; explicit
    //    deletes are always caught by the suppress-set.)
    let (schema, append_records) = source
        .current_records(name, &changed, tenant)
        .await
        .map_err(|e| ExecutionError::Context(format!("olap-merge appends {name}: {e}")))?;
    let mut appends = Vec::new();
    if !append_records.is_empty() {
        let append_batch = proxima_records_to_record_batch(&append_records, &schema)
            .map_err(|e| ExecutionError::Context(format!("olap-merge append batch {name}: {e}")))?;
        let normalized = RecordBatch::try_new(base_schema, append_batch.columns().to_vec())
            .map_err(|e| {
                ExecutionError::Context(format!("olap-merge append schema {name}: {e}"))
            })?;
        appends.push(normalized);
    }

    // 4. Register the merge: the base streams, minus every changed oid's stale
    //    copy, beside the changed rows (ADR-097 P3.1 PR 9 — no base MemTable).
    //    Wrap outside the merge with ABAC when active so BOTH base and WAL
    //    appends are filtered by the mandatory row policy.
    let merged = crate::query::execution::layer_a::olap_merge::OlapMergeTable::try_new(
        base,
        table.pk_column.as_str(),
        changed.into_iter().collect::<HashSet<String>>(),
        appends,
    )
    .map_err(|e| {
        ExecutionError::Context(format!(
            "olap-merge pk column `{}` not in base {name}: {e}",
            table.pk_column
        ))
    })?;
    let provider: Arc<dyn datafusion::datasource::TableProvider> = match abac_policy {
        Some(policy) => wrap_parquet_provider_with_abac(name, Arc::new(merged), policy)?,
        None => Arc::new(merged),
    };
    register(provider)
        .map_err(|e| ExecutionError::Context(format!("olap-merge register {name}: {e}")))?;
    Ok(())
}

/// A failure of the engine's own planning and collection, typed for the one
/// caller that classifies it by its kind: the `FROM`-less `SELECT`
/// ([`constant_select`]), which answers a PostgreSQL wire.
///
/// It is private to this module. Every other caller of the engine — the
/// execution trait, its stream, the pinned-table description — receives
/// [`ExecutionError::Execution`] with the text it always received,
/// `{phase}: {error}`, through the conversion below; the public
/// [`ExecutionError`] has no variant for it.
#[derive(Debug)]
#[cfg(feature = "datafusion-integration")]
enum EngineFailure {
    /// The engine's own failure at `phase` of a statement (`sql`, `collect`).
    DataFusion {
        phase: &'static str,
        source: datafusion::error::DataFusionError,
    },
    /// Any other failure of the same step, as every engine reports it.
    Other(ExecutionError),
}

/// `df` with the row cap of `controls` pushed into its plan, so the executor
/// stops early instead of materializing the whole result. Under
/// [`RowLimitMode::Error`] one row more is fetched, to tell a result at the
/// cap from one past it.
#[cfg(feature = "datafusion-integration")]
fn cap_rows(
    df: datafusion::prelude::DataFrame,
    controls: &ExecutionControls,
) -> Result<datafusion::prelude::DataFrame, ExecutionError> {
    match controls.max_rows {
        Some(max_rows) => {
            let fetch = match controls.row_limit_mode {
                RowLimitMode::Truncate => max_rows,
                RowLimitMode::Error => max_rows.saturating_add(1),
            };
            df.limit(0, Some(fetch))
                .map_err(|e| ExecutionError::Planning(format!("apply row cap: {e}")))
        }
        None => Ok(df),
    }
}

/// The frontend's refusal with its SQLSTATE in front, as the surfaces read it.
#[cfg(feature = "datafusion-integration")]
fn planning_refusal(refusal: FrontendError) -> ExecutionError {
    ExecutionError::Planning(match refusal {
        FrontendError::Refused { sqlstate, message } => format!("{sqlstate}: {message}"),
        other => other.to_string(),
    })
}

/// The engine's own failure at `phase`, typed.
#[cfg(feature = "datafusion-integration")]
fn typed(phase: &'static str, error: datafusion::error::DataFusionError) -> EngineFailure {
    EngineFailure::DataFusion {
        phase,
        source: error,
    }
}

#[cfg(feature = "datafusion-integration")]
impl From<ExecutionError> for EngineFailure {
    fn from(error: ExecutionError) -> Self {
        EngineFailure::Other(error)
    }
}

/// What every caller but the `FROM`-less `SELECT` gets: the same variant and
/// the same text as before the typed failure existed.
#[cfg(feature = "datafusion-integration")]
impl From<EngineFailure> for ExecutionError {
    fn from(failure: EngineFailure) -> Self {
        match failure {
            EngineFailure::DataFusion { phase, source } => {
                ExecutionError::Execution(format!("{phase}: {source}"))
            }
            EngineFailure::Other(error) => error,
        }
    }
}

/// A SELECT without a FROM (`SELECT 1 + 1`): evaluated by the engine with no
/// table source.
///
/// The caller (`relational_pipeline::from_less_select`) proves the statement
/// names no relation and is within the bounds its walks can take. This module
/// plans it in a session made by the OLAP floor's session factory, with
/// DataFusion's SQL planner and the floor's row cap, collects it partition by
/// partition, converts it with the shared result conversion, and classifies a
/// failure for a PostgreSQL wire.
#[cfg(feature = "datafusion-integration")]
pub(crate) mod constant_select {
    use super::{DataFusionLocalEngine, EngineFailure, arrow_schema_to_relational};
    use crate::query::execution::engine::{
        ExecutionControls, ExecutionError, ExecutionPipelineResult,
    };
    use crate::query::table_write_plan::ComputeBackend;
    use arrow_schema::ArrowError;
    use datafusion::error::DataFusionError;
    use proximadb_data_model::ProximaType;
    use proximadb_runtime::OwnedPortIdentity;

    /// Whether the engine refused a projection for two expressions with one
    /// name ("Projections require unique expression names …"), under whichever
    /// context it was reported.
    fn is_duplicate_projection_error(error: &DataFusionError) -> bool {
        match error {
            DataFusionError::Context(_, inner) | DataFusionError::Diagnostic(_, inner) => {
                is_duplicate_projection_error(inner)
            }
            DataFusionError::Shared(inner) => is_duplicate_projection_error(inner),
            DataFusionError::Collection(errors) => errors.iter().any(is_duplicate_projection_error),
            DataFusionError::Plan(message) => {
                message.contains("Projections require unique expression names")
            }
            _ => false,
        }
    }

    use crate::datafusion::logical_lowering::result_labels::{
        leftmost_select, result_identifier, select_name,
    };

    /// A FROM-less SELECT the engine refused because two of its columns derive
    /// one name, written again so that it plans, with the names PostgreSQL gives
    /// its columns.
    struct Renamed {
        sql: String,
        /// One name per result column, in order.
        columns: Vec<String>,
    }

    /// `SELECT $1, $2` is planned as `CAST(NULL AS INTEGER), CAST(NULL AS
    /// INTEGER)` and `SELECT 'a', 'a'` as two columns named after their literal:
    /// the engine refuses a projection with two expressions of one name, where
    /// PostgreSQL answers it (both columns `?column?`). The statement is
    /// written again with a private alias on every unaliased column, which
    /// makes the names unique for the engine, and the columns are then named as
    /// PostgreSQL names them: the alias where there is one, a function's name,
    /// a cast's type, and `?column?` for anything else. Columns the statement
    /// itself gives one name twice (`SELECT 1 AS a, 2 AS a`) stay the engine's
    /// error. `None` where the text is not one query with a `SELECT` first.
    fn rename_unnamed_columns(sql: &str) -> Option<Renamed> {
        let mut statements =
            sqlparser::parser::Parser::parse_sql(&sqlparser::dialect::GenericDialect {}, sql)
                .ok()?;
        let [sqlparser::ast::Statement::Query(query)] = statements.as_mut_slice() else {
            return None;
        };
        let select = leftmost_select(&query.body)?;
        let mut columns = Vec::with_capacity(select.projection.len());
        for item in &select.projection {
            let name = select_name(item)?;
            columns.push(name);
        }
        if !alias_unnamed_in_set_expr(&mut query.body) {
            return Some(Renamed {
                sql: String::new(),
                columns,
            });
        }
        Some(Renamed {
            sql: statements[0].to_string(),
            columns,
        })
    }

    /// The names PostgreSQL gives the columns of the FROM-less SELECT `sql`,
    /// read off the statement as the client wrote it: the alias, a function's
    /// name, a cast's type, and `?column?` for anything else — a parameter
    /// (`$1`) included. A statement with parameters is planned with each one
    /// replaced (by a typed NULL at Parse, by its value at Bind), and the
    /// engine names a column after what it planned: `SELECT $1, $2` bound
    /// with 41 and 42 was described with columns named after the values, a
    /// text parameter's value became a column name, and a NUL in it went
    /// into the RowDescription. `None` where the text is not one query with a
    /// `SELECT` first.
    ///
    /// The parse here and the rendering in [`rename_unnamed_columns`] recurse
    /// once per level of the statement. pgwire reaches this through
    /// `relational_pipeline::postgresql_column_names`, which answers `None`
    /// for a statement past the bounds before calling this; within them the
    /// tree is shallow enough.
    pub(crate) fn postgresql_column_names(sql: &str) -> Option<Vec<String>> {
        rename_unnamed_columns(sql).map(|renamed| renamed.columns)
    }

    /// Give every unaliased column of the set operation's SELECTs a private
    /// alias, and say whether anything changed. A loop over the operation's
    /// spine and its parenthesised operands, not a recursion: the spine is as
    /// long as the statement has operands, and one level per operand overflowed
    /// a worker's stack.
    fn alias_unnamed_in_set_expr(body: &mut sqlparser::ast::SetExpr) -> bool {
        use sqlparser::ast::{Ident, SelectItem, SetExpr};
        const PRIVATE_ALIAS: &str = "__proximadb_unnamed_";
        let mut pending = vec![body];
        let mut changed = false;
        while let Some(body) = pending.pop() {
            match body {
                SetExpr::Select(select) => {
                    // A caller can already have named a column with this prefix.
                    // Reserve every explicit alias before assigning private ones.
                    let reserved: std::collections::HashSet<_> = select
                        .projection
                        .iter()
                        .filter_map(|item| {
                            if let SelectItem::ExprWithAlias { alias, .. } = item {
                                Some(result_identifier(alias))
                            } else {
                                None
                            }
                        })
                        .collect();
                    let mut index = 0usize;
                    for item in &mut select.projection {
                        if let SelectItem::UnnamedExpr(expr) = item {
                            let private = loop {
                                let candidate = format!("{PRIVATE_ALIAS}{index}");
                                index += 1;
                                if !reserved.contains(&candidate) {
                                    break candidate;
                                }
                            };
                            let owned = std::mem::replace(
                                expr,
                                sqlparser::ast::Expr::Value(
                                    sqlparser::ast::Value::Null.with_empty_span(),
                                ),
                            );
                            *item = SelectItem::ExprWithAlias {
                                expr: owned,
                                alias: Ident::with_quote('"', private),
                            };
                            changed = true;
                        }
                    }
                }
                SetExpr::SetOperation { left, right, .. } => {
                    pending.push(right);
                    pending.push(left);
                }
                SetExpr::Query(query) => pending.push(query.body.as_mut()),
                _ => {}
            }
        }
        changed
    }

    /// The message of a syntax error PostgreSQL answers and the engine's
    /// parser does not: a column alias in single quotes or backticks
    /// (`SELECT version() 'garbage'`), which the engine reads as an alias and
    /// answers. `None` where the statement is not one query.
    fn syntax_postgresql_rejects(sql: &str) -> Option<String> {
        use sqlparser::ast::{SelectItem, SetExpr};

        fn first_rejected(body: &SetExpr) -> Option<String> {
            match body {
                SetExpr::Select(select) => select.projection.iter().find_map(|item| {
                    let SelectItem::ExprWithAlias { alias, .. } = item else {
                        return None;
                    };
                    let quote = alias.quote_style?;
                    (quote != '"').then(|| {
                        format!("syntax error at or near \"{quote}{}{quote}\"", alias.value)
                    })
                }),
                SetExpr::SetOperation { left, right, .. } => {
                    first_rejected(left).or_else(|| first_rejected(right))
                }
                SetExpr::Query(query) => first_rejected(&query.body),
                _ => None,
            }
        }

        let statements =
            sqlparser::parser::Parser::parse_sql(&sqlparser::dialect::GenericDialect {}, sql)
                .ok()?;
        let [sqlparser::ast::Statement::Query(query)] = statements.as_slice() else {
            return None;
        };
        // The generic parser accepts parametric functions from other
        // dialects. DataFusion can silently discard their first argument
        // list. Reject that syntax on both Describe and Execute, even when
        // the call is nested inside a larger expression.
        use sqlparser::ast::{Expr, FunctionArguments, visit_expressions};
        use std::ops::ControlFlow;
        let extra_arguments = visit_expressions(query.as_ref(), |expr| match expr {
            Expr::Function(call) if !matches!(call.parameters, FunctionArguments::None) => {
                ControlFlow::Break(())
            }
            _ => ControlFlow::Continue(()),
        });
        if extra_arguments.is_break() {
            return Some("syntax error at second function argument list".to_string());
        }
        first_rejected(&query.body)
    }

    /// The constant arithmetic PostgreSQL refuses before it runs a statement
    /// and the engine evaluates by its own rules instead: DataFusion wraps
    /// integer arithmetic (`9223372036854775807 + 1` is the bigint minimum,
    /// where PostgreSQL answers 22003 `bigint out of range`; `SELECT $1 + $1`
    /// with a smallint `16384` is -32768, 22003 `smallint out of range`), and
    /// a NUMERIC literal beyond the numeric format (`0e10000000000`) is read
    /// as a value. Read with the same fold the record reader's WHERE uses —
    /// each typed parameter as the `CAST` of its type, as Bind writes it —
    /// on both Describe and Execute. `None` where nothing refuses.
    ///
    /// An operand PostgreSQL does not evaluate raises neither 22003 nor
    /// 22012: a CASE branch whose constant condition rules it out, an argument
    /// after COALESCE's first non-NULL constant, the right side of `false AND`
    /// and `true OR` (`CASE WHEN $1 = 0 THEN 0 ELSE 100 / $1 END`). Where the
    /// deciding constant is not one the fold reads (a function call), a
    /// division by zero is left to the engine, which raises it if it gets
    /// there; an overflow is refused here, because the engine's integers wrap
    /// (`CASE WHEN length('a') = 2 THEN 1 ELSE 9223372036854775807 + 1 END`).
    fn constant_arithmetic_postgresql_refuses(sql: &str) -> Option<DataFusionSqlError> {
        use crate::query::sql_frontend::parser::{SqlFrontendParser, is_arithmetic_operator};
        use proximadb_catalog::relational::{
            RelationalConstraintKind, RelationalConstraintViolation,
        };
        use sqlparser::ast::{
            BinaryOperator, Expr, FunctionArg, FunctionArgExpr, FunctionArguments, UnaryOperator,
            Value, Visit, Visitor,
        };
        use std::ops::ControlFlow;

        struct Refusals {
            parser: SqlFrontendParser,
            /// The operands PostgreSQL does not evaluate (`Some(false)`) and
            /// those the fold cannot tell of (`None`), by address: the visitor
            /// hands out the statement's own nodes.
            unevaluated: std::collections::HashMap<*const Expr, Option<bool>>,
            /// How many operands of the first kind enclose the node visited.
            skipped: usize,
            /// How many of the second kind do.
            undecided: usize,
            /// The constant whose operands are being visited: its fold has
            /// read them all.
            folded: Option<*const Expr>,
        }

        impl Refusals {
            fn mark_unevaluated(&mut self, expr: &Expr) {
                match expr {
                    Expr::Case {
                        operand,
                        conditions,
                        else_result,
                        ..
                    } => {
                        let branches = self.parser.unevaluated_case_branches(
                            operand.as_deref(),
                            conditions,
                            else_result.as_deref(),
                        );
                        self.unevaluated.extend(
                            branches
                                .into_iter()
                                .map(|(branch, reached)| (std::ptr::from_ref(branch), reached)),
                        );
                    }
                    Expr::BinaryOp {
                        left,
                        op: op @ (BinaryOperator::And | BinaryOperator::Or),
                        right,
                    } => {
                        let reached = self
                            .parser
                            .evaluates_right_operand(left, matches!(op, BinaryOperator::Or));
                        if reached != Some(true) {
                            self.unevaluated
                                .insert(std::ptr::from_ref(right.as_ref()), reached);
                        }
                    }
                    Expr::Function(call)
                        if call.name.to_string().eq_ignore_ascii_case("coalesce") =>
                    {
                        let FunctionArguments::List(list) = &call.args else {
                            return;
                        };
                        let mut reached = Some(true);
                        for argument in &list.args {
                            let FunctionArg::Unnamed(FunctionArgExpr::Expr(argument)) = argument
                            else {
                                return;
                            };
                            if reached != Some(true) {
                                self.unevaluated
                                    .insert(std::ptr::from_ref(argument), reached);
                            }
                            reached = match self.parser.constant_is_null(argument) {
                                Some(true) => reached,
                                Some(false) => Some(false),
                                None => reached.and_then(|reached| (!reached).then_some(false)),
                            };
                        }
                    }
                    _ => {}
                }
            }

            /// What folding `expr` refuses. One that is a constant is noted, so
            /// that its operands are not each folded again.
            fn fold(&mut self, expr: &Expr) -> Option<RelationalConstraintViolation> {
                match self.parser.folds_to_a_constant(expr) {
                    Ok(constant) => {
                        self.folded = constant.then_some(std::ptr::from_ref(expr));
                        None
                    }
                    Err(violation) => self.evaluated(Some(violation)),
                }
            }

            fn violation(&mut self, expr: &Expr) -> Option<RelationalConstraintViolation> {
                match expr {
                    // Read where the token is written, evaluated or not.
                    Expr::Value(value) => match &value.value {
                        Value::Number(number, _)
                            if number.parse::<i64>().is_err()
                                && crate::services::dml::DmlService::numeric_literal_overflows(
                                    number,
                                ) =>
                        {
                            proximadb_catalog::relational::find_relational_constraint_violation(
                                &crate::services::dml::DmlService::numeric_format_overflow(),
                            )
                            .cloned()
                        }
                        _ => None,
                    },
                    Expr::BinaryOp { op, .. } if is_arithmetic_operator(op) => self.fold(expr),
                    Expr::UnaryOp {
                        op: UnaryOperator::Minus,
                        ..
                    } => self.fold(expr),
                    _ => None,
                }
            }

            /// `violation`, unless evaluating the operand is what raises it
            /// and nothing evaluates it. An operator its types do not define
            /// is refused wherever it is written.
            fn evaluated(
                &self,
                violation: Option<RelationalConstraintViolation>,
            ) -> Option<RelationalConstraintViolation> {
                violation.filter(|violation| match violation.kind {
                    RelationalConstraintKind::NumericValueOutOfRange => self.skipped == 0,
                    RelationalConstraintKind::DivisionByZero => {
                        self.skipped == 0 && self.undecided == 0
                    }
                    _ => true,
                })
            }

            /// The count of enclosing operands `expr` belongs to, if to any.
            fn enclosing(&mut self, expr: &Expr) -> Option<&mut usize> {
                match self.unevaluated.get(&std::ptr::from_ref(expr))? {
                    None => Some(&mut self.undecided),
                    Some(_) => Some(&mut self.skipped),
                }
            }
        }

        impl Visitor for Refusals {
            type Break = RelationalConstraintViolation;

            fn pre_visit_expr(&mut self, expr: &Expr) -> ControlFlow<Self::Break> {
                if self.folded.is_some() {
                    return ControlFlow::Continue(());
                }
                if let Some(count) = self.enclosing(expr) {
                    *count += 1;
                }
                self.mark_unevaluated(expr);
                self.violation(expr)
                    .map_or(ControlFlow::Continue(()), ControlFlow::Break)
            }

            fn post_visit_expr(&mut self, expr: &Expr) -> ControlFlow<Self::Break> {
                if self.folded == Some(std::ptr::from_ref(expr)) {
                    self.folded = None;
                }
                if self.folded.is_some() {
                    return ControlFlow::Continue(());
                }
                if let Some(count) = self.enclosing(expr) {
                    *count -= 1;
                }
                ControlFlow::Continue(())
            }
        }

        let statements =
            sqlparser::parser::Parser::parse_sql(&sqlparser::dialect::GenericDialect {}, sql)
                .ok()?;
        let mut refusals = Refusals {
            parser: SqlFrontendParser::new(),
            unevaluated: std::collections::HashMap::new(),
            skipped: 0,
            undecided: 0,
            folded: None,
        };
        match statements.visit(&mut refusals) {
            ControlFlow::Break(violation) => Some(DataFusionSqlError::with_message(
                violation.sqlstate(),
                &violation.message,
            )),
            ControlFlow::Continue(()) => None,
        }
    }

    /// What a statement's own text refuses before the engine plans it, read
    /// on both Describe and Execute: a syntax PostgreSQL rejects (42601), then
    /// the constant arithmetic or NUMERIC literal it refuses (22003, 22012).
    fn statement_refusal(sql: &str) -> Option<DataFusionSqlError> {
        if let Some(message) = syntax_postgresql_rejects(sql) {
            return Some(DataFusionSqlError::with_message("42601", &message));
        }
        constant_arithmetic_postgresql_refuses(sql)
    }

    /// [`constant_arithmetic_postgresql_refuses`] for a test, by the whole
    /// statement.
    #[cfg(test)]
    pub(crate) fn constant_arithmetic_postgresql_refuses_for_test(
        sql: &str,
    ) -> Option<DataFusionSqlError> {
        constant_arithmetic_postgresql_refuses(sql)
    }

    /// The result columns (name, type) of a FROM-less SELECT, read from the
    /// plan of it — the columns Execute emits. Plans, never runs.
    pub(crate) async fn describe(
        sql: &str,
        identity: &OwnedPortIdentity,
    ) -> Result<Vec<(String, ProximaType)>, DataFusionSqlError> {
        if let Some(error) = statement_refusal(sql) {
            return Err(error);
        }
        let (session, frame, names) = plan(sql, identity, ExecutionControls::default()).await?;
        drop(session);
        let mut columns: Vec<(String, ProximaType)> =
            arrow_schema_to_relational(frame.schema().as_arrow())
                .columns
                .into_iter()
                .map(|column| (column.name, column.ty))
                .collect();
        if let Some(names) = names.filter(|names| names.len() == columns.len()) {
            for (column, name) in columns.iter_mut().zip(names) {
                column.0 = name;
            }
        }
        Ok(columns)
    }

    /// Evaluate a FROM-less SELECT and convert its rows like every other
    /// DataFusion answer.
    pub(crate) async fn execute(
        sql: &str,
        identity: &OwnedPortIdentity,
        controls: ExecutionControls,
    ) -> Result<ExecutionPipelineResult, DataFusionSqlError> {
        if let Some(error) = statement_refusal(sql) {
            return Err(error);
        }
        let started = std::time::Instant::now();
        let outcome: Result<ExecutionPipelineResult, EngineFailure> = async {
            // The session is held until after collection: the frame was planned
            // against it.
            let (_session, frame, names) = plan(sql, identity, controls.clone()).await?;
            // Partition by partition, in order: a UNION ALL plans one
            // partition per operand, and collecting them as they finished
            // answered `SELECT 1 UNION ALL SELECT 2` with 2 first, where
            // PostgreSQL answers its operands left to right. A limit above
            // them merges the partitions into one, also as they finish, so
            // that merge reads them in order too ([`in_order`]).
            let arrow_schema = frame.schema().as_arrow().clone();
            let task = std::sync::Arc::new(frame.task_ctx());
            let physical = frame
                .create_physical_plan()
                .await
                .and_then(in_order::coalesced_in_order)
                .map_err(|e| super::typed("collect", e))?;
            let batches: Vec<arrow_array::RecordBatch> =
                datafusion::physical_plan::collect_partitioned(physical, task)
                    .await
                    .map_err(|e| super::typed("collect", e))?
                    .into_iter()
                    .flatten()
                    .collect();
            let mut result =
                DataFusionLocalEngine::collected_rows(&arrow_schema, &batches, &controls)?;
            if let Some(names) = names.filter(|names| names.len() == result.schema.columns.len()) {
                for (column, name) in result.schema.columns.iter_mut().zip(names) {
                    column.name = name;
                }
            }
            Ok(result)
        }
        .await;
        // ADR-030 / TD-158: time the execution so the billing observer can
        // attribute compute to this engine at scope close (no-op outside a trace).
        crate::observability::io_trace::record_compute_ms(
            &crate::query::compute_scheduler::backend_label(&ComputeBackend::DataFusionLocal),
            started.elapsed().as_millis() as u64,
        );
        outcome.map_err(DataFusionSqlError::from)
    }

    /// `version()` in a FROM-less SELECT: the server's version string, the
    /// one pgwire answers `SELECT version()` with. The engine's own names the
    /// engine, its version and the host it runs on ("Apache DataFusion
    /// 56.0.0, aarch64 on macos"), which `SELECT version()::text` and
    /// `SELECT version(), version()` sent to the client. Registered under the
    /// name given: the engine looks a schema-qualified call up as written, so
    /// `pg_catalog.version()` needs a function of that name, which
    /// `SELECT pg_catalog.version()::text` failed with 42883 without
    /// (PostgreSQL and the text answer before this change answer it).
    fn server_version_udf(name: &'static str) -> datafusion::logical_expr::ScalarUDF {
        use datafusion::common::ScalarValue;
        use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};

        create_udf(
            name,
            Vec::new(),
            arrow_schema::DataType::Utf8,
            Volatility::Immutable,
            std::sync::Arc::new(|_| {
                Ok(ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                    crate::network::postgres::protocol::PGWIRE_SERVER_VERSION.to_string(),
                ))))
            }),
        )
    }

    /// Plan `sql` with the OLAP floor's session and DataFusion's SQL planner,
    /// and nothing to read: no catalog table, no pinned provider, and no vector
    /// or graph port, so the two cross-modal table functions that need a port
    /// are not registered. The session's own functions are pure row-wise
    /// kernels, `version()` is the server's ([`server_version_udf`]), and a
    /// table function is reachable only through a `FROM`, which the caller
    /// (`relational_pipeline::is_constant_select`) has refused. The shared
    /// relational frontend, which the table path tries first, declines every
    /// FROM-less SELECT, so it is not asked.
    ///
    /// The third element is the column names to report where the statement was
    /// written again for the engine ([`rename_unnamed_columns`]).
    async fn plan(
        sql: &str,
        identity: &OwnedPortIdentity,
        controls: ExecutionControls,
    ) -> Result<
        (
            datafusion::prelude::SessionContext,
            datafusion::prelude::DataFrame,
            Option<Vec<String>>,
        ),
        EngineFailure,
    > {
        controls.check_cancelled()?;
        let session_start = std::time::Instant::now();
        let session =
            crate::datafusion::create_session_context_with_ports(None, None, identity.clone())
                .map_err(|e| ExecutionError::Context(format!("session: {e}")))?;
        session.register_udf(server_version_udf("version"));
        session.register_udf(server_version_udf("pg_catalog.version"));
        crate::observability::io_trace::record_session_ms(
            session_start.elapsed().as_millis() as u64
        );
        let plan_start = std::time::Instant::now();
        let (frame, names) = match frame(&session, sql, &controls).await {
            Ok(frame) => (frame, None),
            Err(EngineFailure::DataFusion { source, phase })
                if is_duplicate_projection_error(&source) =>
            {
                match rename_unnamed_columns(sql).filter(|renamed| !renamed.sql.is_empty()) {
                    Some(renamed) => (
                        frame(&session, &renamed.sql, &controls).await?,
                        Some(renamed.columns),
                    ),
                    None => return Err(EngineFailure::DataFusion { phase, source }),
                }
            }
            Err(other) => return Err(other),
        };
        crate::observability::io_trace::record_plan_ms(plan_start.elapsed().as_millis() as u64);
        super::record_logical_plan_geometry(frame.logical_plan());
        Ok((session, frame, names))
    }

    /// `sql` planned in `session`, with the row cap of `controls`.
    async fn frame(
        session: &datafusion::prelude::SessionContext,
        sql: &str,
        controls: &ExecutionControls,
    ) -> Result<datafusion::prelude::DataFrame, EngineFailure> {
        let frame = super::engine_sql(session, sql)
            .await
            .map_err(|e| super::typed("sql", e))?;
        Ok(super::cap_rows(frame, controls)?)
    }

    /// Merging partitions in their order. DataFusion merges a plan's
    /// partitions into one (`CoalescePartitionsExec`, below every limit) by
    /// running them all and taking batches as they arrive, so a `UNION ALL`
    /// of FROM-less SELECTs under a `LIMIT`, an `OFFSET` or Execute's row cap
    /// answered whichever operand finished first (`SELECT 1 UNION ALL SELECT
    /// 2 LIMIT 1` answered 2). Here each such merge is replaced by one that
    /// runs the partitions one after another, first to last: the operands
    /// are constants, so running them in turn costs nothing.
    mod in_order {
        use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
        use datafusion::error::Result as DFResult;
        use datafusion::execution::{SendableRecordBatchStream, TaskContext};
        use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
        use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
        use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
        use datafusion::physical_plan::limit::GlobalLimitExec;
        use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
        use datafusion::physical_plan::{
            DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, Partitioning,
            PlanProperties,
        };
        use futures::{StreamExt, TryStreamExt};
        use std::sync::Arc;

        /// `plan` with every `CoalescePartitionsExec` replaced by a merge in
        /// partition order, its row limit kept.
        pub(super) fn coalesced_in_order(
            plan: Arc<dyn ExecutionPlan>,
        ) -> DFResult<Arc<dyn ExecutionPlan>> {
            plan.transform_up(|node| {
                let Some(coalesce) = node.downcast_ref::<CoalescePartitionsExec>() else {
                    return Ok(Transformed::no(node));
                };
                let merged: Arc<dyn ExecutionPlan> =
                    Arc::new(InOrderCoalesceExec::new(Arc::clone(coalesce.input())));
                Ok(Transformed::yes(match node.fetch() {
                    Some(fetch) => Arc::new(GlobalLimitExec::new(merged, 0, Some(fetch))),
                    None => merged,
                }))
            })
            .map(|transformed| transformed.data)
        }

        /// One partition: the input's partitions, first to last.
        #[derive(Debug)]
        struct InOrderCoalesceExec {
            input: Arc<dyn ExecutionPlan>,
            properties: Arc<PlanProperties>,
        }

        impl InOrderCoalesceExec {
            fn new(input: Arc<dyn ExecutionPlan>) -> Self {
                let properties = Arc::new(PlanProperties::new(
                    EquivalenceProperties::new(input.schema()),
                    Partitioning::UnknownPartitioning(1),
                    EmissionType::Incremental,
                    Boundedness::Bounded,
                ));
                Self { input, properties }
            }
        }

        impl DisplayAs for InOrderCoalesceExec {
            fn fmt_as(
                &self,
                _t: DisplayFormatType,
                f: &mut std::fmt::Formatter,
            ) -> std::fmt::Result {
                write!(f, "InOrderCoalesceExec")
            }
        }

        impl ExecutionPlan for InOrderCoalesceExec {
            fn name(&self) -> &str {
                "InOrderCoalesceExec"
            }

            fn properties(&self) -> &Arc<PlanProperties> {
                &self.properties
            }

            fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
                vec![&self.input]
            }

            fn with_new_children(
                self: Arc<Self>,
                mut children: Vec<Arc<dyn ExecutionPlan>>,
            ) -> DFResult<Arc<dyn ExecutionPlan>> {
                Ok(Arc::new(Self::new(children.swap_remove(0))))
            }

            fn execute(
                &self,
                _partition: usize,
                context: Arc<TaskContext>,
            ) -> DFResult<SendableRecordBatchStream> {
                let input = Arc::clone(&self.input);
                let partitions = input.output_partitioning().partition_count();
                // Each partition is started only when the one before it ended.
                let batches = futures::stream::iter(0..partitions)
                    .map(move |partition| input.execute(partition, Arc::clone(&context)))
                    .try_flatten();
                Ok(Box::pin(RecordBatchStreamAdapter::new(
                    self.schema(),
                    batches,
                )))
            }

            fn apply_expressions(
                &self,
                _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
            ) -> DFResult<TreeNodeRecursion> {
                Ok(TreeNodeRecursion::Continue)
            }
        }
    }

    /// A DataFusion failure classified for a PostgreSQL wire: the SQLSTATE of
    /// its kind, and the message to send with it.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) struct DataFusionSqlError {
        sqlstate: &'static str,
        message: String,
    }

    impl DataFusionSqlError {
        pub(crate) fn sqlstate(&self) -> &'static str {
            self.sqlstate
        }

        pub(crate) fn into_message(self) -> String {
            self.message
        }

        /// PostgreSQL's classification, read from the error's KIND wherever
        /// DataFusion has one: its SQL parser's rejection is a syntax error
        /// (42601); an Arrow arithmetic fault keeps Arrow's own distinction
        /// between division by zero (22012), an overflow (22003) and any other
        /// computation fault of the user's data (22000); a value that cannot be
        /// cast or parsed is an invalid text representation (22P02); an
        /// exhausted resource is 53200. Two failures DataFusion reports by
        /// message only are recognised by that message, anchored at its first
        /// character: an undefined function (`Invalid function '…'`, 42883) and
        /// an unknown column (42703). Anything else is XX000, with the engine's
        /// own message.
        pub(crate) fn classify(error: &DataFusionError) -> Self {
            match error {
                DataFusionError::Context(_, inner) => Self::classify(inner),
                DataFusionError::Diagnostic(_, inner) => Self::classify(inner),
                DataFusionError::Shared(inner) => Self::classify(inner),
                DataFusionError::Collection(errors) => match errors.first() {
                    Some(first) => Self::classify(first),
                    None => Self::unclassified(error),
                },
                DataFusionError::SQL(parser, _) => Self::syntax_error(parser),
                DataFusionError::ArrowError(arrow, _) => Self::classify_arrow(arrow, error),
                DataFusionError::SchemaError(schema, _) => Self::classify_schema(schema, error),
                DataFusionError::Plan(message) => Self::classify_plan(message, error),
                DataFusionError::NotImplemented(message) => Self::feature_not_supported(message),
                DataFusionError::ExecutionJoin(join) if join.is_cancelled() => Self::cancelled(),
                #[cfg(feature = "native-sql-tiles")]
                DataFusionError::External(cause) => {
                    use crate::datafusion::native_tiles::NativeFailure;
                    match cause.downcast_ref::<NativeFailure>() {
                        Some(NativeFailure::Cancelled) => Self::cancelled(),
                        Some(NativeFailure::Cardinality) => {
                            Self::with_message("21000", &cause.to_string())
                        }
                        None => Self::unclassified(error),
                    }
                }
                DataFusionError::ResourcesExhausted(message) => {
                    Self::with_message("53200", message)
                }
                other => Self::unclassified(other),
            }
        }

        /// DataFusion's SQL parser rejected the statement. The SQLSTATE says it
        /// in PostgreSQL's words; the message keeps the parser's own detail.
        fn syntax_error(parser: &sqlparser::parser::ParserError) -> Self {
            let detail = parser.to_string();
            let detail = detail.strip_prefix("sql parser error: ").unwrap_or(&detail);
            Self {
                sqlstate: "42601",
                message: format!("syntax error: {detail}"),
            }
        }

        fn classify_arrow(arrow: &ArrowError, whole: &DataFusionError) -> Self {
            match arrow {
                ArrowError::DivideByZero => Self {
                    sqlstate: "22012",
                    message: "division by zero".to_string(),
                },
                ArrowError::ArithmeticOverflow(message) => Self::with_message("22003", message),
                ArrowError::CastError(message) | ArrowError::ParseError(message) => {
                    Self::with_message("22P02", message)
                }
                ArrowError::ComputeError(message) => Self::with_message("22000", message),
                ArrowError::InvalidArgumentError(message) => Self::with_message("22023", message),
                ArrowError::MemoryError(message) => Self::with_message("53200", message),
                ArrowError::NotYetImplemented(message) => Self::feature_not_supported(message),
                _ => Self::unclassified(whole),
            }
        }

        fn classify_schema(
            schema: &datafusion::common::SchemaError,
            whole: &DataFusionError,
        ) -> Self {
            match schema {
                datafusion::common::SchemaError::FieldNotFound { field, .. } => Self {
                    sqlstate: "42703",
                    message: format!("column \"{}\" does not exist", field.flat_name()),
                },
                datafusion::common::SchemaError::AmbiguousReference { field } => Self {
                    sqlstate: "42702",
                    message: format!("column reference \"{}\" is ambiguous", field.flat_name()),
                },
                _ => Self::unclassified(whole),
            }
        }

        /// Three planning errors are reported by message only, and each has
        /// PostgreSQL's code for "no such function or operator for these
        /// types" (42883): `Invalid function '…'`, a function DataFusion does
        /// not know; `Function '…' expects … No function matches the given
        /// name and argument types …`, one it knows with other argument types;
        /// and `Cannot coerce … to valid types`, operands no operator or
        /// function takes together. Every other planning error stays XX000
        /// with the engine's message.
        fn classify_plan(message: &str, whole: &DataFusionError) -> Self {
            match message
                .strip_prefix("Invalid function '")
                .and_then(|rest| rest.split_once('\''))
            {
                Some((name, _)) => Self {
                    sqlstate: "42883",
                    message: format!("function {name} does not exist"),
                },
                None if message.starts_with("Function '")
                    && message
                        .contains("No function matches the given name and argument types") =>
                {
                    Self::with_message("42883", message)
                }
                None if message.starts_with("Cannot coerce ") => {
                    Self::with_message("42883", message)
                }
                None => Self::unclassified(whole),
            }
        }

        fn feature_not_supported(message: &str) -> Self {
            Self {
                sqlstate: "0A000",
                message: message.to_string(),
            }
        }

        fn cancelled() -> Self {
            Self {
                sqlstate: "57014",
                message: "canceling statement due to user request".to_string(),
            }
        }

        fn with_message(sqlstate: &'static str, message: &str) -> Self {
            Self {
                sqlstate,
                message: message.to_string(),
            }
        }

        fn unclassified(error: &DataFusionError) -> Self {
            Self {
                sqlstate: "XX000",
                message: error.to_string(),
            }
        }
    }

    impl std::fmt::Display for DataFusionSqlError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "{}: {}", self.sqlstate, self.message)
        }
    }

    impl From<EngineFailure> for DataFusionSqlError {
        fn from(failure: EngineFailure) -> Self {
            match failure {
                EngineFailure::DataFusion { source, .. } => Self::classify(&source),
                EngineFailure::Other(ExecutionError::Cancelled) => Self::cancelled(),
                EngineFailure::Other(other) => Self::with_message("XX000", &other.to_string()),
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use proximadb_data_model::ProximaValue;

        /// A tenant-scoped identity: a constant select reads no table, but a
        /// test should not lean on the tenant-less default the repository's
        /// identity guard lists.
        fn identity() -> OwnedPortIdentity {
            proximadb_runtime::PortIdentity::for_tenant("constant-select-test").into_owned()
        }

        fn run<F: std::future::Future>(future: F) -> F::Output {
            crate::query::execution::test_runtime::run_sync(future)
        }

        #[test]
        fn all_set_operations_on_constant_selects_preserve_one_copy() {
            // The window and join plans spawn partition tasks even without a table.
            crate::query::execution::test_runtime::run_with_timeout(15, async {
                for op in ["INTERSECT ALL", "EXCEPT ALL"] {
                    let sql = format!("(SELECT 7 AS k UNION ALL SELECT 7) {op} SELECT 7");
                    let result = execute(&sql, &identity(), ExecutionControls::default())
                        .await
                        .unwrap();
                    assert_eq!(result.rows, vec![vec![ProximaValue::Int64(7)]], "{op}");
                    assert_eq!(result.schema.columns.len(), 1);
                    assert_eq!(result.schema.columns[0].name, "k");
                }
            })
        }

        #[test]
        fn constant_select_is_evaluated_and_described_as_the_engine_types_it() {
            run(async {
                let result = execute(
                    "SELECT 1 + 1 AS two, 'x' AS letter",
                    &identity(),
                    ExecutionControls::default(),
                )
                .await
                .expect("the engine evaluates a FROM-less SELECT");
                let columns: Vec<(&str, &ProximaType)> = result
                    .schema
                    .columns
                    .iter()
                    .map(|c| (c.name.as_str(), &c.ty))
                    .collect();
                assert_eq!(
                    columns,
                    vec![
                        ("two", &ProximaType::Int64),
                        ("letter", &ProximaType::String)
                    ]
                );
                assert_eq!(
                    result.rows,
                    vec![vec![
                        ProximaValue::Int64(2),
                        ProximaValue::String("x".to_string())
                    ]]
                );

                let described = describe("SELECT NULL AS nothing, 1.5", &identity())
                    .await
                    .expect("a FROM-less SELECT plans");
                assert_eq!(
                    described,
                    vec![
                        ("nothing".to_string(), ProximaType::String),
                        ("Float64(1.5)".to_string(), ProximaType::Float64)
                    ]
                );

                // A NULL literal is a NULL cell, not an empty string: its column
                // has the NULL type, which `SELECT` alone produces.
                let null = execute(
                    "SELECT NULL AS nothing",
                    &identity(),
                    ExecutionControls::default(),
                )
                .await
                .expect("the engine evaluates SELECT NULL");
                assert_eq!(null.rows, vec![vec![ProximaValue::Null]]);
                assert_eq!(null.schema.columns[0].ty, ProximaType::String);
            });
        }

        #[test]
        fn constant_select_failures_are_classified_by_kind() {
            run(async {
                let failure = |sql: &'static str| async move {
                    execute(sql, &identity(), ExecutionControls::default())
                        .await
                        .err()
                        .unwrap_or_else(|| panic!("{sql:?} must fail"))
                };
                let division = failure("SELECT 1/0").await;
                assert_eq!(division.sqlstate(), "22012");
                assert_eq!(division.into_message(), "division by zero");

                let unknown_function = failure("SELECT nosuch_function(1)").await;
                assert_eq!(unknown_function.sqlstate(), "42883");
                assert_eq!(
                    unknown_function.into_message(),
                    "function nosuch_function does not exist"
                );

                let syntax = failure("SELECT 1 +").await;
                assert_eq!(syntax.sqlstate(), "42601", "{syntax}");
                assert!(syntax.into_message().starts_with("syntax error: "));

                let unknown_column = failure("SELECT nosuch_col").await;
                assert_eq!(unknown_column.sqlstate(), "42703", "{unknown_column}");
                assert_eq!(
                    unknown_column.into_message(),
                    "column \"nosuch_col\" does not exist"
                );

                // A function that exists with other argument types, and two
                // operands no operator takes together: PostgreSQL codes both
                // 42883, with the engine's own detail kept.
                let other_argument_types = failure("SELECT abs('5')").await;
                assert_eq!(other_argument_types.sqlstate(), "42883");
                let detail = other_argument_types.into_message();
                assert!(
                    detail.contains("abs") && detail.contains("No function matches"),
                    "{detail}"
                );

                let incoercible = failure("SELECT 1 + '1'").await;
                assert_eq!(incoercible.sqlstate(), "42883", "{incoercible}");
            });
        }

        /// Two columns the engine derives one name for (`SELECT 'a', 'a'`, a
        /// `SELECT $1, $2` planned as two `CAST(NULL AS INTEGER)`) are planned
        /// again and named as PostgreSQL names them: `?column?` for a literal,
        /// the type for a cast, the function's name, the statement's own alias.
        /// The engine refused them, so Describe reported no column and Execute
        /// sent two.
        ///
        /// Fails without the second planning at `described`.
        #[test]
        fn two_columns_of_one_name_are_planned_again_and_named_as_postgresql_names_them() {
            crate::query::execution::test_runtime::run_with_timeout(30, async {
                let names = |sql: &'static str| async move {
                    describe(sql, &identity())
                        .await
                        .unwrap_or_else(|error| panic!("{sql:?}: {error}"))
                        .into_iter()
                        .map(|(name, _)| name)
                        .collect::<Vec<_>>()
                };
                assert_eq!(names("SELECT 'a', 'a'").await, ["?column?", "?column?"]);
                assert_eq!(names("SELECT 1, 1").await, ["?column?", "?column?"]);
                assert_eq!(
                    names(
                        "SELECT CAST(NULL AS INTEGER), CAST(NULL AS INTEGER), CAST(NULL AS TEXT)"
                    )
                    .await,
                    ["int4", "int4", "text"]
                );
                assert_eq!(
                    names("SELECT abs(-1), 'a', 'a', 1 AS one").await,
                    ["abs", "?column?", "?column?", "one"]
                );
                assert_eq!(
                    names("SELECT 2 AS v UNION ALL SELECT $1::INTEGER").await,
                    ["v"]
                );
                let result = execute("SELECT 'a', 'a'", &identity(), ExecutionControls::default())
                    .await
                    .expect("planned again");
                assert_eq!(
                    result.rows,
                    vec![vec![ProximaValue::String("a".to_string()); 2]]
                );
                let names: Vec<&str> = result
                    .schema
                    .columns
                    .iter()
                    .map(|column| column.name.as_str())
                    .collect();
                assert_eq!(names, ["?column?", "?column?"]);

                // A name the statement itself gives twice stays the engine's error.
                let twice = execute(
                    "SELECT 1 AS a, 2 AS a",
                    &identity(),
                    ExecutionControls::default(),
                )
                .await
                .err()
                .expect("two columns the statement names alike are refused");
                assert_eq!(twice.sqlstate(), "XX000", "{twice}");
            });
        }

        /// A column alias in single quotes is a syntax error in PostgreSQL; the
        /// engine's parser reads it as an alias and answered the statement.
        ///
        /// Fails without the check at the first `sqlstate()`.
        #[test]
        fn a_single_quoted_alias_is_a_syntax_error_as_in_postgresql() {
            crate::query::execution::test_runtime::run_with_timeout(30, async {
                for sql in [
                    "SELECT version() 'garbage'",
                    "SELECT 1 `x`",
                    "SELECT 2 AS v UNION ALL SELECT version() 'garbage'",
                ] {
                    let described = describe(sql, &identity()).await.err();
                    let executed = execute(sql, &identity(), ExecutionControls::default())
                        .await
                        .err();
                    for failure in [described, executed] {
                        let failure = failure.unwrap_or_else(|| panic!("{sql:?} must fail"));
                        assert_eq!(failure.sqlstate(), "42601", "{sql:?}: {failure}");
                        assert!(
                            failure
                                .into_message()
                                .starts_with("syntax error at or near "),
                            "{sql:?}"
                        );
                    }
                }
                // A double-quoted alias is PostgreSQL's own.
                assert_eq!(names_of(r#"SELECT 1 "x""#).await, ["x"]);
            });
        }

        /// A `UNION ALL` of FROM-less SELECTs under a `LIMIT`, an `OFFSET` or
        /// Execute's row cap answers its operands left to right, every time.
        /// The engine plans one partition per operand, and a limit over them
        /// took rows as the partitions finished: `SELECT 1 UNION ALL SELECT 2
        /// LIMIT 1` answered 2. PostgreSQL 14.25's answers; each case runs 50
        /// times on a multi-threaded runtime, as the server's.
        #[test]
        fn a_union_all_under_a_limit_answers_its_operands_left_to_right() {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(4)
                .enable_all()
                .build()
                .expect("a multi-threaded runtime");
            let capped = |max_rows: usize| ExecutionControls {
                max_rows: Some(max_rows),
                row_limit_mode: crate::query::execution::engine::RowLimitMode::Truncate,
                ..ExecutionControls::default()
            };
            let cases: [(&str, ExecutionControls, &[i64]); 7] = [
                (
                    "SELECT 1 UNION ALL SELECT 2 LIMIT 1",
                    ExecutionControls::default(),
                    &[1],
                ),
                (
                    "SELECT 1 UNION ALL SELECT 2 LIMIT 2",
                    ExecutionControls::default(),
                    &[1, 2],
                ),
                (
                    "SELECT 1 UNION ALL SELECT 2 UNION ALL SELECT 3 LIMIT 2",
                    ExecutionControls::default(),
                    &[1, 2],
                ),
                (
                    "SELECT 1 UNION ALL SELECT 2 OFFSET 1",
                    ExecutionControls::default(),
                    &[2],
                ),
                (
                    "SELECT 1 UNION ALL SELECT 2 UNION ALL SELECT 3 LIMIT 1 OFFSET 1",
                    ExecutionControls::default(),
                    &[2],
                ),
                (
                    "(SELECT 1 UNION ALL SELECT 2) LIMIT 1",
                    ExecutionControls::default(),
                    &[1],
                ),
                (
                    "SELECT 1 UNION ALL SELECT 2 UNION ALL SELECT 3",
                    capped(2),
                    &[1, 2],
                ),
            ];
            for (sql, controls, expected) in cases {
                for round in 0..50 {
                    let result = runtime
                        .block_on(execute(sql, &identity(), controls.clone()))
                        .unwrap_or_else(|error| panic!("{sql:?}: {error}"));
                    let values: Vec<i64> = result
                        .rows
                        .iter()
                        .map(|row| match row.first() {
                            Some(ProximaValue::Int64(value)) => *value,
                            other => panic!("{sql:?}: not an integer: {other:?}"),
                        })
                        .collect();
                    assert_eq!(values, expected, "{sql:?}, round {round}");
                }
            }
        }

        /// The two walks of a set operation's spine are loops. On a 2 MiB
        /// stack they cross 300,000 operands; a recursion once per operand does
        /// not fit there (the server's workers have 32 MiB, and a statement
        /// with 20,000 operands overflowed one). Fails without either loop by
        /// overflowing the stack, which ends the test process.
        #[test]
        fn the_walks_of_a_set_operations_spine_are_loops() {
            use sqlparser::ast::{SetExpr, SetOperator, SetQuantifier, Statement};
            use sqlparser::dialect::GenericDialect;
            use sqlparser::parser::Parser;

            std::thread::Builder::new()
                .stack_size(2 * 1024 * 1024)
                .spawn(|| {
                    // One query's body, parsed.
                    let body = |sql: &str| -> Box<SetExpr> {
                        let statements = Parser::parse_sql(&GenericDialect {}, sql)
                            .unwrap_or_else(|error| panic!("{sql:?}: {error}"));
                        let Some(Statement::Query(query)) = statements.into_iter().next() else {
                            panic!("{sql:?} is one query");
                        };
                        query.body
                    };
                    let mut spine = body("SELECT 1");
                    let operand = body("VALUES (1)");
                    for _ in 1..300_000 {
                        spine = Box::new(SetExpr::SetOperation {
                            left: spine,
                            op: SetOperator::Union,
                            set_quantifier: SetQuantifier::All,
                            right: operand.clone(),
                        });
                    }
                    let columns = leftmost_select(&spine).map(|select| select.projection.len());
                    assert_eq!(columns, Some(1));
                    assert!(alias_unnamed_in_set_expr(&mut spine));
                    // Dropping a tree this deep recurses once per operand as
                    // well: it is leaked instead.
                    std::mem::forget(spine);
                })
                .expect("spawn")
                .join()
                .expect("the walk stayed within the stack");
        }

        async fn names_of(sql: &'static str) -> Vec<String> {
            describe(sql, &identity())
                .await
                .unwrap_or_else(|error| panic!("{sql:?}: {error}"))
                .into_iter()
                .map(|(name, _)| name)
                .collect()
        }
    }
}

#[cfg(all(test, feature = "datafusion-integration"))]
mod ordered_dv_base_tests {
    use super::dv_base_is_ordered;

    /// Only a manifest-opened base at EXACTLY the recorded version, with the
    /// kill switch on, may serve deletion vectors beside a non-empty delta.
    #[test]
    fn only_the_recorded_publication_is_an_ordered_dv_base() {
        // (opened, recorded, enabled) -> ordered
        let cases = [
            ((Some(4), Some(4), true), true),
            ((Some(5), Some(4), true), false), // a newer (external/orphan) snapshot
            ((Some(3), Some(4), true), false), // an older base than recorded
            ((None, Some(4), true), false),    // listed or cached open: unproven
            ((Some(4), None, true), false),    // the layout records no version
            ((None, None, true), false),       // None == None must not qualify
            ((Some(4), Some(4), false), false), // the kill switch
        ];
        for ((opened, recorded, enabled), want) in cases {
            assert_eq!(
                dv_base_is_ordered(opened, recorded, enabled),
                want,
                "opened={opened:?} recorded={recorded:?} enabled={enabled}"
            );
        }
    }
}

#[cfg(all(test, feature = "datafusion-integration"))]
mod quoted_table_tests {
    use super::tables_quoted_as_written;
    use sqlparser::dialect::GenericDialect;
    use sqlparser::parser::Parser;

    /// The statement as the parser writes it, so that spacing and `AS` do not matter.
    fn as_parsed(sql: &str) -> String {
        Parser::parse_sql(&GenericDialect {}, sql).expect(sql)[0].to_string()
    }

    #[test]
    fn each_name_becomes_the_name_of_its_own_source() {
        let mut wrong = Vec::new();
        for (sql, renamed) in [
            (
                "SELECT a.N FROM Shop.solo a JOIN shop.solo b ON a.id = b.id",
                r#"SELECT "a".N FROM "Shop"."solo" a JOIN "shop"."solo" b ON "a".id = "b".id"#,
            ),
            // The name of a table stands for it without its schema; the default schema may
            // be written.
            (
                "SELECT Solo.id FROM public.Solo JOIN solo ON public.Solo.id = solo.id",
                r#"SELECT "Solo#0".id FROM "public"."Solo" AS "Solo#0" JOIN "public"."solo" AS "solo#1" ON "Solo#0".id = "solo#1".id"#,
            ),
            (
                "SELECT Shop.solo.* FROM Shop.solo ORDER BY solo.id",
                r#"SELECT "solo#0".* FROM "Shop"."solo" AS "solo#0" ORDER BY "solo#0".id"#,
            ),
            // No table is written so: the one that differs in case is meant.
            (
                "SELECT SOLO.id FROM Shop.solo JOIN t ON t.id = SOLO.id",
                r#"SELECT "solo#0".id FROM "Shop"."solo" AS "solo#0" JOIN "public"."t" AS "t#1" ON "t#1".id = "solo#0".id"#,
            ),
            // A table beside a `WITH` of its name; the query of the `WITH` reads the table.
            (
                "WITH Solo AS (SELECT Solo.id FROM Solo) SELECT Solo.id FROM Solo JOIN public.Solo p ON p.id = Solo.id",
                r#"WITH Solo AS (SELECT "Solo#0".id FROM "public"."Solo" AS "Solo#0") SELECT "solo".id FROM Solo JOIN "public"."Solo" p ON "p".id = "solo".id"#,
            ),
            // A name in a subquery is the inner query's first, then the outer one's.
            (
                "SELECT Solo.id FROM Solo WHERE EXISTS (SELECT 1 FROM T solo WHERE solo.id = 1) \
                 AND EXISTS (SELECT 1 FROM Shop.solo WHERE Shop.solo.id = public.Solo.id)",
                r#"SELECT "Solo#0".id FROM "public"."Solo" AS "Solo#0" WHERE EXISTS (SELECT 1 FROM "public"."T" solo WHERE "solo".id = 1) AND EXISTS (SELECT 1 FROM "Shop"."solo" AS "solo#1" WHERE "solo#1".id = "Solo#0".id)"#,
            ),
            // Each side of a UNION has its own tables.
            (
                "SELECT Solo.id FROM Solo UNION ALL SELECT solo.id FROM Shop.solo",
                r#"SELECT "Solo#0".id FROM "public"."Solo" AS "Solo#0" UNION ALL SELECT "solo#1".id FROM "Shop"."solo" AS "solo#1""#,
            ),
            (
                "SELECT (Solo.id) FROM Solo, (SELECT a.id FROM Shop.solo a) WHERE Solo.id = 1",
                r#"SELECT ("Solo#0".id) FROM "public"."Solo" AS "Solo#0", (SELECT "a".id FROM "Shop"."solo" a) AS "derived#1" WHERE "Solo#0".id = 1"#,
            ),
            (
                "(SELECT Solo.id FROM Solo ORDER BY Solo.id LIMIT 1) UNION ALL (SELECT id FROM Shop.solo)",
                r#"(SELECT "Solo#0".id FROM "public"."Solo" AS "Solo#0" ORDER BY "Solo#0".id LIMIT 1) UNION ALL (SELECT id FROM "Shop"."solo" AS "solo#1")"#,
            ),
            // An output is called as the statement wrote it.
            (
                "SELECT max(Solo.id) FROM Solo",
                r#"SELECT max("Solo#0".id) AS "max(Solo.id)" FROM "public"."Solo" AS "Solo#0""#,
            ),
            (
                "SELECT Solo.tags[1] FROM Solo",
                r#"SELECT "Solo#0".tags[1] AS "Solo.tags[1]" FROM "public"."Solo" AS "Solo#0""#,
            ),
        ] {
            let given = tables_quoted_as_written(sql);
            if given.as_deref() != Some(as_parsed(renamed).as_str()) {
                wrong.push(format!("{sql}\n  gave {given:?}"));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    #[test]
    fn a_name_without_one_certain_source_refuses_the_statement() {
        for sql in [
            "SELECT (",
            // Either table; none; one in another case inside, the spelling outside.
            "SELECT solo.id FROM Shop.solo JOIN shop.solo ON true",
            "SELECT other.id FROM Shop.solo",
            "SELECT 1 FROM Solo WHERE EXISTS (SELECT 1 FROM solo WHERE Solo.id = 1)",
            // An alias hides the table.
            "SELECT Shop.solo.id FROM Shop.solo a",
            "SELECT public.solo.id FROM Shop.solo solo",
            // Forms whose names are not read.
            "SELECT 1 FROM (Shop.solo JOIN shop.solo ON Shop.solo.id = shop.solo.id) x",
            "(SELECT id FROM Solo ORDER BY id) ORDER BY Solo.id",
            "SELECT count(Solo.*) FROM Solo",
            // Columns and names the planner would read from another source.
            "SELECT * FROM Solo LEFT JOIN Shop.solo USING (id)",
            "SELECT id FROM Solo JOIN Shop.solo USING (id)",
            "SELECT 1 FROM Solo x WHERE EXISTS ((SELECT x.id FROM T x) ORDER BY x.n LIMIT 1)",
            "SELECT 1 FROM Solo WHERE EXISTS (SELECT 1 FROM T NATURAL JOIN U WHERE id = 1)",
            "SELECT 1 FROM T Solo JOIN U solo ON true",
            "WITH RECURSIVE a AS (SELECT id FROM solo), solo AS (SELECT 1 AS id) SELECT id FROM a",
            "SELECT id FROM Solo FOR UPDATE OF Solo",
            r#"WITH "Shop.solo" AS (SELECT 1 AS id) SELECT id FROM Shop.solo"#,
            // The alias that would be given is taken.
            r#"SELECT "Solo#0".id FROM T "Solo#0", Solo"#,
        ] {
            assert_eq!(tables_quoted_as_written(sql), None, "{sql}");
        }
    }
}

#[cfg(test)]
mod geometry_tests {
    use super::measure_logical_geometry;
    use datafusion::logical_expr::{LogicalPlanBuilder, col, lit};

    #[test]
    fn logical_geometry_measures_chain_depth_and_blocking() {
        // values → filter → sort → limit: depth 4, one leaf, one breaker (sort).
        let plan = LogicalPlanBuilder::values(vec![vec![lit(1i64)]])
            .expect("values")
            .filter(lit(true))
            .expect("filter")
            .sort(vec![col("column1").sort(true, false)])
            .expect("sort")
            .limit(0, Some(10))
            .expect("limit")
            .build()
            .expect("build");
        let (depth, nodes, leaves, fanout, blocking, ops) = measure_logical_geometry(&plan);
        assert_eq!(depth, 4);
        assert_eq!(nodes, 4);
        assert_eq!(leaves, 1);
        assert_eq!(fanout, 1);
        assert_eq!(blocking, 1, "sort is the only breaker in the chain");
        let get = |k: &str| ops.iter().find(|(l, _)| *l == k).map(|(_, n)| *n);
        assert_eq!(get("values"), Some(1));
        assert_eq!(get("filter"), Some(1));
        assert_eq!(get("sort"), Some(1));
        assert_eq!(get("limit"), Some(1));
    }

    #[test]
    fn logical_geometry_measures_expression_subquery_branches() {
        use datafusion::logical_expr::exists;
        use std::sync::Arc;
        // Subquery branch: values → filter (depth 2, 2 nodes, 0 breakers).
        let sub = LogicalPlanBuilder::values(vec![vec![lit(1i64)]])
            .expect("values")
            .filter(lit(true))
            .expect("filter")
            .build()
            .expect("build");
        // Outer: filter(EXISTS(sub)) is the root (depth 1), values below it
        // (depth 2); the branch hangs off the filter node.
        let plan = LogicalPlanBuilder::values(vec![vec![lit(2i64)]])
            .expect("values")
            .filter(exists(Arc::new(sub)))
            .expect("filter")
            .build()
            .expect("build");
        let (depth, nodes, leaves, _fanout, blocking, ops) = measure_logical_geometry(&plan);
        // Outer tree: filter(1) + values(2). Branch folds beneath the filter:
        // parent_depth(1) + 1 + sub_depth(2) = 4.
        assert_eq!(depth, 4, "deepest path runs through the subquery branch");
        assert_eq!(nodes, 4, "outer 2 + branch 2");
        assert_eq!(leaves, 2, "one leaf per side");
        assert_eq!(blocking, 1, "the decorrelated join is a breaker");
        let get = |k: &str| ops.iter().find(|(l, _)| *l == k).map(|(_, n)| *n);
        assert_eq!(get("filter"), Some(2), "both filters counted");
        assert_eq!(get("values"), Some(2));
    }

    #[test]
    fn logical_geometry_counts_union_fanout() {
        let side = || LogicalPlanBuilder::values(vec![vec![lit(1i64)]]).expect("values");
        let plan = side()
            .union(side().build().expect("build"))
            .expect("union")
            .build()
            .expect("build");
        let (depth, nodes, leaves, fanout, blocking, _) = measure_logical_geometry(&plan);
        assert_eq!(depth, 2);
        assert_eq!(nodes, 3);
        assert_eq!(leaves, 2);
        assert_eq!(fanout, 2);
        assert_eq!(blocking, 0, "union streams; not a breaker in OpKind terms");
    }

    #[tokio::test]
    async fn denied_parquet_table_registers_schema_qualified_name() {
        let ctx = datafusion::prelude::SessionContext::new();
        let schema = std::sync::Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("id", arrow_schema::DataType::Int64, false),
            arrow_schema::Field::new("dept", arrow_schema::DataType::Utf8, true),
        ]));
        super::register_denied_parquet_table(
            &ctx,
            "shop.orders",
            false,
            std::sync::Arc::clone(&schema),
        )
        .expect("schema-qualified denied parquet table must register cleanly");
        let df = ctx
            .sql("SELECT id, dept FROM shop.orders")
            .await
            .expect("plan select against denied schema-qualified table");
        assert_eq!(df.schema().fields().len(), 2);
        let batches = df.collect().await.expect("collect denied empty stream");
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(
            total_rows, 0,
            "denied schema-qualified table returns 0 rows"
        );
    }
}

#[cfg(all(test, feature = "datafusion-integration"))]
mod lookup_tests {
    use super::*;
    use proximadb_relational_frontend::CatalogLookup;

    /// A dot inside quotes is part of a name: `"shop.orders"` and `shop.orders` are
    /// two tables, and neither stands for the other.
    #[test]
    fn a_dotted_name_is_not_a_schema_and_a_table() {
        let holding = |name: &str| ParquetSchemaCatalog {
            schemas: HashMap::from([(
                SqlName::statement_key(name),
                std::sync::Arc::new(RelationalSchema::new(Vec::new())),
            )]),
        };
        for (held, asked) in [
            ("shop.orders", r#""shop.orders""#),
            (r#""shop.orders""#, "shop.orders"),
        ] {
            assert!(
                holding(held).lookup_table(asked).is_none(),
                "{held} {asked}"
            );
        }
        // Without quotes another case is meant as the same name.
        assert!(holding("shop.orders").lookup_table("Shop.Orders").is_some());
    }
}
