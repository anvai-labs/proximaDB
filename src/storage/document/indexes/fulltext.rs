// Full-text search index using Tantivy
//
// Provides:
// - Tokenized text indexing
// - BM25 ranking
// - Phrase queries
// - Fuzzy matching

use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, anyhow};
use tantivy::collector::TopDocs;
use tantivy::directory::MmapDirectory;
use tantivy::query::{BooleanQuery, Occur, Query, QueryParser, TermQuery};
use tantivy::schema::{Field, FieldType, IndexRecordOption, STORED, Schema, TEXT, Value};
use tantivy::tokenizer::TokenStream;
use tantivy::{DocAddress, Index, IndexReader, IndexWriter, ReloadPolicy, TantivyDocument, Term};

/// Default Tantivy writer heap budget (15 MB — Tantivy's minimum per-thread arena).
const DEFAULT_WRITER_MEMORY_BUDGET: usize = 15_000_000;

/// Monotonic counter for unique staging/backup directory names during persistent schema migration.
static SCHEMA_MIGRATION_SEQ: AtomicU64 = AtomicU64::new(0);

/// Reserved sibling directory on the same filesystem for atomic `add_field()`
/// staging and backup directories so migration artifacts can never collide with
/// user collection names under `fulltext/<collection>`.
const MIGRATION_WORKSPACE_DIR: &str = ".proximadb_migrations";

#[derive(Debug, Clone)]
struct MigrationCandidate {
    modified: std::time::SystemTime,
    pid: u32,
    seq: u64,
    path: std::path::PathBuf,
}

/// Parse `{prefix}{pid}.{seq}` strictly as two ASCII-digit integers.
fn parse_migration_dir_name(name: &str, prefix: &str) -> Option<(u32, u64)> {
    let rest = name.strip_prefix(prefix)?;
    let (pid_str, seq_str) = rest.split_once('.')?;
    if pid_str.is_empty()
        || seq_str.is_empty()
        || !pid_str.bytes().all(|b| b.is_ascii_digit())
        || !seq_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let pid = pid_str.parse::<u32>().ok()?;
    let seq = seq_str.parse::<u64>().ok()?;
    Some((pid, seq))
}

/// Sort migration recovery candidates newest-first using mtime, then numeric
/// monotonic sequence number (`seq=10` beats `seq=9`), then `pid`.
fn sort_migration_candidates(list: &mut [MigrationCandidate]) {
    list.sort_by(|a, b| {
        b.modified
            .cmp(&a.modified)
            .then_with(|| b.seq.cmp(&a.seq))
            .then_with(|| b.pid.cmp(&a.pid))
    });
}

use jsonpath_rust::JsonPathQuery;
use proximadb_records::ProximaTree;
use proximadb_search_types::search_params::LexicalQueryMode;
use serde_json::Value as JsonValue;

use crate::core::search::sql_value_filter::proxima_tree_to_json_map;

/// Full-text search index for a collection
pub struct FullTextIndex {
    /// Collection name
    #[allow(dead_code)]
    collection: String,
    /// Tantivy index
    index: Index,
    /// Index writer, lazily initialized on first write so read-only / idle
    /// collections do not allocate a Tantivy writer heap.
    writer: RwLock<Option<IndexWriter>>,
    /// Index reader for searching
    reader: IndexReader,
    /// Schema
    #[allow(dead_code)]
    schema: Schema,
    /// Document ID field
    id_field: Field,
    /// Indexed text fields by path
    text_fields: RwLock<HashMap<String, Field>>,
    /// Disk directory for persistent indexes (None = in-memory)
    persistent_dir: Option<std::path::PathBuf>,
}

impl FullTextIndex {
    /// Create a new in-memory full-text index (for tests and backward compatibility)
    pub fn new(collection: &str) -> Result<Self> {
        let mut schema_builder = Schema::builder();
        let id_field = schema_builder.add_text_field("_id", STORED);
        let schema = schema_builder.build();

        let index = Index::create_in_ram(schema.clone());
        Self::from_index(collection, index, schema, id_field, None)
    }

    /// Create a disk-persisted full-text index at the given directory
    ///
    /// `text_fields` lists the field names to index (e.g., `["title", "body"]`).
    /// If the directory already contains a valid index with matching schema,
    /// it is reopened — preserving previously indexed data across restarts.
    /// If the directory is empty, a new index is created with the given fields.
    pub fn new_persistent(collection: &str, data_dir: &Path) -> Result<Self> {
        let index_dir = data_dir.join("fulltext").join(collection);
        Self::recover_interrupted_migration(&index_dir)?;
        std::fs::create_dir_all(&index_dir)
            .context("Failed to create full-text index directory")?;

        let mmap_dir = MmapDirectory::open(&index_dir)
            .context("Failed to open mmap directory for full-text index")?;

        // Try to open an existing index first
        if let Ok(index) = Index::open(mmap_dir.clone()) {
            let schema = index.schema();
            let id_field = schema
                .get_field("_id")
                .context("Existing index missing _id field")?;
            return Self::from_index(collection, index, schema, id_field, Some(index_dir));
        }

        // No existing index — create a fresh one with just _id
        let mut schema_builder = Schema::builder();
        let id_field = schema_builder.add_text_field("_id", STORED);
        let schema = schema_builder.build();

        let index = Index::create_in_dir(&index_dir, schema.clone())
            .context("Failed to create persistent full-text index")?;

        Self::from_index(collection, index, schema, id_field, Some(index_dir))
    }

    /// Recover from a process crash during `add_field()`'s two-rename directory
    /// swap (`dir -> backup`, `staging -> dir`).
    ///
    /// - If `index_dir` already holds a valid Tantivy index, clean up any
    ///   orphaned sibling `{name}.backup.*` / `{name}.migrating.*` directories.
    /// - If `index_dir` is absent or does not contain a valid Tantivy index,
    ///   restore the newest valid `{name}.backup.*` sibling (preferred, as it
    ///   was the live committed index) — or, if no valid backup exists, the
    ///   newest valid `{name}.migrating.*` sibling — into `index_dir`, then
    ///   clean up remaining orphaned siblings.
    fn recover_interrupted_migration(index_dir: &Path) -> Result<()> {
        let Some(parent) = index_dir.parent() else {
            return Ok(());
        };
        let migration_root = parent.join(MIGRATION_WORKSPACE_DIR);
        if !migration_root.is_dir() {
            return Ok(());
        }
        let Some(base_name) = index_dir.file_name().and_then(|n| n.to_str()) else {
            return Ok(());
        };

        let backup_prefix = format!("{base_name}.backup.");
        let migrating_prefix = format!("{base_name}.migrating.");

        let mut backups: Vec<MigrationCandidate> = Vec::new();
        let mut stagings: Vec<MigrationCandidate> = Vec::new();

        for entry in std::fs::read_dir(&migration_root).with_context(|| {
            format!(
                "Failed to scan full-text migration directory '{}' for interrupted migrations",
                migration_root.display()
            )
        })? {
            let Ok(entry) = entry else {
                continue;
            };
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let Some(name) = entry.file_name().to_str().map(ToOwned::to_owned) else {
                continue;
            };
            let modified = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(std::time::UNIX_EPOCH);
            if let Some((pid, seq)) = parse_migration_dir_name(&name, &backup_prefix) {
                backups.push(MigrationCandidate {
                    modified,
                    pid,
                    seq,
                    path,
                });
            } else if let Some((pid, seq)) = parse_migration_dir_name(&name, &migrating_prefix) {
                stagings.push(MigrationCandidate {
                    modified,
                    pid,
                    seq,
                    path,
                });
            }
        }

        if backups.is_empty() && stagings.is_empty() {
            return Ok(());
        }

        sort_migration_candidates(&mut backups);
        sort_migration_candidates(&mut stagings);

        let is_valid_fulltext_index = |p: &Path| {
            Index::open_in_dir(p)
                .ok()
                .is_some_and(|idx| idx.schema().get_field("_id").is_ok())
        };
        let live_valid = index_dir.is_dir() && is_valid_fulltext_index(index_dir);
        let mut restored_from: Option<std::path::PathBuf> = None;

        if !live_valid {
            let candidate = backups
                .iter()
                .chain(stagings.iter())
                .map(|c| &c.path)
                .find(|p| is_valid_fulltext_index(p))
                .cloned();

            if let Some(source) = candidate {
                if index_dir.exists() {
                    std::fs::remove_dir_all(index_dir).with_context(|| {
                        format!(
                            "Failed to remove incomplete full-text directory '{}' before crash recovery",
                            index_dir.display()
                        )
                    })?;
                }
                std::fs::rename(&source, index_dir).with_context(|| {
                    format!(
                        "Failed to restore interrupted full-text migration '{}' to '{}'",
                        source.display(),
                        index_dir.display()
                    )
                })?;
                restored_from = Some(source);
            }
        }

        // Clean up orphaned migration directories for this collection once live
        // state is established (skipping whichever path was just renamed to index_dir).
        if live_valid || restored_from.is_some() {
            for candidate in backups.into_iter().chain(stagings) {
                if restored_from.as_ref() != Some(&candidate.path) {
                    let _ = std::fs::remove_dir_all(&candidate.path);
                }
            }
        }

        Ok(())
    }

    /// Shared constructor from an already-created Tantivy Index
    fn from_index(
        collection: &str,
        index: Index,
        schema: Schema,
        id_field: Field,
        persistent_dir: Option<std::path::PathBuf>,
    ) -> Result<Self> {
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::OnCommitWithDelay)
            .try_into()
            .context("Failed to create index reader")?;

        Ok(Self {
            collection: collection.to_string(),
            index,
            writer: RwLock::new(None),
            reader,
            schema,
            id_field,
            text_fields: RwLock::new(HashMap::new()),
            persistent_dir,
        })
    }

    /// Ensure the Tantivy writer exists, allocating it lazily on the first write.
    fn with_writer<T, F>(&self, op: F) -> Result<T>
    where
        F: FnOnce(&mut IndexWriter) -> Result<T>,
    {
        let mut guard = self
            .writer
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.is_none() {
            let writer = self
                .index
                .writer(DEFAULT_WRITER_MEMORY_BUDGET)
                .context("Failed to create index writer")?;
            *guard = Some(writer);
        }
        let writer = guard
            .as_mut()
            .ok_or_else(|| anyhow!("Full-text index writer unavailable after initialization"))?;
        op(writer)
    }

    #[cfg(test)]
    fn has_writer(&self) -> bool {
        self.writer
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_some()
    }

    /// Snapshot all stored string fields of live committed documents so they can be
    /// re-indexed non-destructively when extending the schema.
    fn snapshot_committed_documents(&self) -> Result<Vec<Vec<(String, String)>>> {
        self.reader
            .reload()
            .context("Failed to reload index reader before schema migration")?;
        let searcher = self.reader.searcher();
        let old_schema = self.index.schema();
        let mut saved_docs = Vec::new();

        for (segment_ord, segment_reader) in searcher.segment_readers().iter().enumerate() {
            for doc_id in segment_reader.doc_ids_alive() {
                let doc: TantivyDocument = searcher
                    .doc(DocAddress::new(segment_ord as u32, doc_id))
                    .with_context(|| {
                        format!(
                            "Failed to read stored document ({segment_ord}, {doc_id}) during schema migration"
                        )
                    })?;
                let mut field_values = Vec::new();
                for (field, field_entry) in old_schema.fields() {
                    let field_name = field_entry.name();
                    for value in doc.get_all(field) {
                        if let Some(text) = value.as_str() {
                            field_values.push((field_name.to_string(), text.to_string()));
                        }
                    }
                }
                if !field_values.is_empty() {
                    saved_docs.push(field_values);
                }
            }
        }

        Ok(saved_docs)
    }

    /// Re-index previously snapshotted documents into `target_index` and commit,
    /// dropping the temporary migration writer before returning so idle indexes
    /// retain zero resident writer heap.
    fn populate_migrated_documents(
        target_index: &Index,
        schema: &Schema,
        saved_docs: Vec<Vec<(String, String)>>,
    ) -> Result<()> {
        if saved_docs.is_empty() {
            return Ok(());
        }
        let mut migration_writer = target_index
            .writer(DEFAULT_WRITER_MEMORY_BUDGET)
            .context("Failed to create index writer for extended schema migration")?;
        for field_values in saved_docs {
            let mut tantivy_doc = TantivyDocument::default();
            for (field_name, text) in field_values {
                if let Ok(field) = schema.get_field(&field_name) {
                    tantivy_doc.add_text(field, &text);
                }
            }
            migration_writer.add_document(tantivy_doc)?;
        }
        migration_writer
            .commit()
            .context("Failed to commit migrated documents for extended schema")?;
        migration_writer
            .wait_merging_threads()
            .context("Failed to wait for migration writer merge threads")?;
        Ok(())
    }

    /// Add a field to be indexed.
    ///
    /// If the field already exists in the index schema (e.g., from a prior
    /// persistent session), it is reused without rebuilding. Otherwise any
    /// buffered writes/deletes are committed first, existing documents are
    /// snapshotted, and the index is rebuilt with the extended schema
    /// (`TEXT | STORED`) via a crash-safe sibling staging directory swap for
    /// persistent indexes.
    pub fn add_field(&mut self, path: &str) -> Result<()> {
        let mut text_fields = self
            .text_fields
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        if text_fields.contains_key(path) {
            return Ok(()); // Already registered
        }

        // Try to find the field in the existing index schema (works for re-opened indexes)
        if let Ok(field) = self.index.schema().get_field(path) {
            text_fields.insert(path.to_string(), field);
            return Ok(());
        }

        drop(text_fields);

        // Flush any buffered writes/deletes before snapshotting so uncommitted
        // operations are preserved across schema rebuild. No-op if writer is None.
        self.commit()?;

        // Drain any background merge/GC threads from the active writer before
        // snapshotting and swapping directories so nothing writes or GCs inside
        // the old directory after the swap.
        let old_writer = {
            let mut writer_guard = self.writer.write().unwrap_or_else(|p| p.into_inner());
            writer_guard.take()
        };
        if let Some(writer) = old_writer {
            writer
                .wait_merging_threads()
                .context("Failed to drain Tantivy merge threads before schema migration")?;
        }

        // Snapshot committed documents before recreating the index so adding a
        // field is non-destructive. Legacy indexes with non-STORED fields are
        // handled gracefully by copying whatever stored fields exist.
        let saved_docs = self.snapshot_committed_documents()?;

        // Collect all existing non-_id fields from both the active schema and
        // the registered text_fields map in deterministic order.
        let mut all_existing_fields: BTreeSet<String> = self
            .index
            .schema()
            .fields()
            .map(|(_, entry)| entry.name().to_string())
            .filter(|name| name != "_id")
            .collect();
        {
            let existing = self.text_fields.read().unwrap_or_else(|p| p.into_inner());
            for existing_path in existing.keys() {
                if existing_path != "_id" {
                    all_existing_fields.insert(existing_path.clone());
                }
            }
        }

        // Rebuild the index schema with TEXT | STORED so future add_field()
        // calls can also preserve committed documents.
        let mut schema_builder = Schema::builder();
        let new_id_field = schema_builder.add_text_field("_id", STORED);
        for existing_path in &all_existing_fields {
            schema_builder.add_text_field(existing_path, TEXT | STORED);
        }
        let new_text_field = schema_builder.add_text_field(path, TEXT | STORED);
        let new_schema = schema_builder.build();

        // Build the new index safely before mutating `self` or live disk state.
        let (new_index, new_reader, backup_to_remove) = if let Some(ref dir) = self.persistent_dir {
            let seq = SCHEMA_MIGRATION_SEQ.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let parent = dir.parent().ok_or_else(|| {
                anyhow!(
                    "Persistent full-text index directory '{}' has no parent",
                    dir.display()
                )
            })?;
            let name = dir.file_name().and_then(|n| n.to_str()).ok_or_else(|| {
                anyhow!(
                    "Persistent full-text index directory '{}' has invalid name",
                    dir.display()
                )
            })?;
            let migration_root = parent.join(MIGRATION_WORKSPACE_DIR);
            let staging_dir = migration_root.join(format!("{name}.migrating.{pid}.{seq}"));
            let backup_dir = migration_root.join(format!("{name}.backup.{pid}.{seq}"));

            std::fs::create_dir_all(&staging_dir).with_context(|| {
                format!(
                    "Failed to create staging directory '{}' for schema migration",
                    staging_dir.display()
                )
            })?;

            // Build, populate, and commit inside the staging directory. Drop
            // both the writer and staging Index before renaming so all file
            // handles and directory locks are released.
            let stage_result: Result<()> = (|| {
                let staging_index = Index::create_in_dir(&staging_dir, new_schema.clone())
                    .context("Failed to create staged persistent index with new field")?;
                Self::populate_migrated_documents(&staging_index, &new_schema, saved_docs)?;
                Ok(())
            })();
            if let Err(err) = stage_result {
                let _ = std::fs::remove_dir_all(&staging_dir);
                return Err(err);
            }

            // Swap `dir` -> `backup_dir`, then `staging_dir` -> `dir`.
            let had_live_dir = dir.exists();
            if had_live_dir && let Err(err) = std::fs::rename(dir, &backup_dir) {
                let _ = std::fs::remove_dir_all(&staging_dir);
                return Err(err).with_context(|| {
                    format!(
                        "Failed to move live index '{}' to backup '{}'",
                        dir.display(),
                        backup_dir.display()
                    )
                });
            }

            if let Err(err) = std::fs::rename(&staging_dir, dir) {
                if had_live_dir {
                    let _ = std::fs::rename(&backup_dir, dir);
                }
                let _ = std::fs::remove_dir_all(&staging_dir);
                return Err(err).with_context(|| {
                    format!(
                        "Failed to swap staged index '{}' into '{}'",
                        staging_dir.display(),
                        dir.display()
                    )
                });
            }

            // Reopen from live `dir` so MmapDirectory points at `dir`, not `staging_dir`.
            let reopen_result: Result<(Index, IndexReader)> = (|| {
                let reopened = Index::open_in_dir(dir)
                    .context("Failed to reopen migrated persistent index")?;
                let reader = reopened
                    .reader_builder()
                    .reload_policy(ReloadPolicy::OnCommitWithDelay)
                    .try_into()
                    .context("Failed to create index reader for extended schema")?;
                reader
                    .reload()
                    .context("Failed to reload index reader for extended schema")?;
                Ok((reopened, reader))
            })();
            match reopen_result {
                Ok((reopened, reader)) => {
                    let backup = if had_live_dir { Some(backup_dir) } else { None };
                    (reopened, reader, backup)
                }
                Err(err) => {
                    let _ = std::fs::remove_dir_all(dir);
                    if had_live_dir {
                        let _ = std::fs::rename(&backup_dir, dir);
                    }
                    return Err(err);
                }
            }
        } else {
            let ram_index = Index::create_in_ram(new_schema.clone());
            Self::populate_migrated_documents(&ram_index, &new_schema, saved_docs)?;
            let reader = ram_index
                .reader_builder()
                .reload_policy(ReloadPolicy::OnCommitWithDelay)
                .try_into()
                .context("Failed to create index reader for extended schema")?;
            reader
                .reload()
                .context("Failed to reload index reader for extended schema")?;
            (ram_index, reader, None)
        };

        // Rebuild text_fields map with fields from the new schema
        let mut new_text_fields = HashMap::new();
        {
            let old_fields = self.text_fields.read().unwrap_or_else(|p| p.into_inner());
            for p in old_fields.keys() {
                if let Ok(f) = new_schema.get_field(p) {
                    new_text_fields.insert(p.clone(), f);
                }
            }
        }
        new_text_fields.insert(path.to_string(), new_text_field);

        // Swap all internals (writer remains None until next write)
        self.index = new_index;
        self.reader = new_reader;
        self.schema = new_schema;
        self.id_field = new_id_field;
        *self.text_fields.write().unwrap_or_else(|p| p.into_inner()) = new_text_fields;

        if let Some(backup_dir) = backup_to_remove {
            let _ = std::fs::remove_dir_all(backup_dir);
        }

        Ok(())
    }

    /// Index a document (TD-106 Slice 7c: canonical `props` tree)
    pub fn index_document(&self, doc_id: &str, document: &ProximaTree) -> Result<()> {
        let mut tantivy_doc = TantivyDocument::default();

        // Add document ID
        tantivy_doc.add_text(self.id_field, doc_id);

        // Extract text from indexed paths
        let text_fields = self
            .text_fields
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for (path, field) in text_fields.iter() {
            if let Some(text) = self.extract_text(document, path) {
                tantivy_doc.add_text(*field, &text);
            }
        }
        drop(text_fields);

        // Add to index (lazily initializing writer on first write)
        self.with_writer(|writer| {
            writer.add_document(tantivy_doc)?;
            Ok(())
        })
    }

    /// Remove a document from the index
    pub fn remove_document(&self, doc_id: &str) -> Result<()> {
        let term = tantivy::Term::from_field_text(self.id_field, doc_id);

        self.with_writer(|writer| {
            writer.delete_term(term);
            Ok(())
        })
    }

    /// Commit pending changes (fast no-op when no writer has been initialized)
    pub fn commit(&self) -> Result<()> {
        let mut guard = self
            .writer
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(writer) = guard.as_mut() {
            writer.commit()?;
        }
        Ok(())
    }

    /// Search ordinary user text. Punctuation is analyzed as text and is never
    /// interpreted as Tantivy query syntax.
    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<(String, f32)>> {
        self.search_with_mode(query, limit, LexicalQueryMode::NaturalLanguage)
    }

    /// Search with an explicit natural-text or advanced-syntax contract.
    pub fn search_with_mode(
        &self,
        query: &str,
        limit: usize,
        mode: LexicalQueryMode,
    ) -> Result<Vec<(String, f32)>> {
        let mut text_fields: Vec<Field> = self
            .text_fields
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .values()
            .cloned()
            .collect();
        text_fields.sort_by_key(|field| field.field_id());

        if text_fields.is_empty() {
            return Ok(vec![]);
        }

        let parsed_query: Box<dyn Query> = match mode {
            LexicalQueryMode::NaturalLanguage => {
                let Some(query) = self.build_natural_language_query(query, &text_fields)? else {
                    return Ok(Vec::new());
                };
                query
            }
            LexicalQueryMode::AdvancedSyntax => {
                let query_parser = QueryParser::for_index(&self.index, text_fields);
                query_parser
                    .parse_query(query)
                    .context("Failed to parse advanced search query")?
            }
        };

        // Execute search
        let searcher = self.reader.searcher();
        let top_docs = searcher
            .search(
                parsed_query.as_ref(),
                &TopDocs::with_limit(limit).order_by_score(),
            )
            .context("Search failed")?;

        // Extract results
        let mut results = Vec::new();
        for (score, doc_address) in top_docs {
            let doc: TantivyDocument = searcher.doc(doc_address)?;
            if let Some(id_value) = doc.get_first(self.id_field)
                && let Some(id) = id_value.as_str()
            {
                results.push((id.to_string(), score));
            }
        }

        Ok(results)
    }

    /// Analyze natural text with each field's configured Tantivy tokenizer and
    /// OR the resulting field terms. This preserves Tantivy BM25 scoring while
    /// bypassing query-language parsing entirely.
    fn build_natural_language_query(
        &self,
        query: &str,
        text_fields: &[Field],
    ) -> Result<Option<Box<dyn Query>>> {
        let schema = self.index.schema();
        let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();
        let mut seen_terms = std::collections::HashSet::new();

        for field in text_fields {
            let field_entry = schema.get_field_entry(*field);
            let FieldType::Str(text_options) = field_entry.field_type() else {
                continue;
            };
            let indexing = text_options
                .get_indexing_options()
                .with_context(|| format!("text field '{}' is not indexed", field_entry.name()))?;
            let tokenizer_name = indexing.tokenizer();
            let mut analyzer = self
                .index
                .tokenizers()
                .get(tokenizer_name)
                .with_context(|| {
                    format!(
                        "tokenizer '{}' for field '{}' is not registered",
                        tokenizer_name,
                        field_entry.name()
                    )
                })?;
            let mut token_stream = analyzer.token_stream(query);
            while token_stream.advance() {
                let token_text = token_stream.token().text.clone();
                if !seen_terms.insert((*field, token_text.clone())) {
                    continue;
                }
                let term = Term::from_field_text(*field, &token_text);
                clauses.push((
                    Occur::Should,
                    Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs)),
                ));
            }
        }

        if clauses.is_empty() {
            Ok(None)
        } else {
            Ok(Some(Box::new(BooleanQuery::new(clauses))))
        }
    }

    /// Extract text value from a JSON path in the canonical `props` tree.
    ///
    /// Renders the tree via the shared `proxima_tree_to_json_map` bridge for the
    /// jsonpath engine, then flattens the matched node(s) to indexable text
    /// (strings/numbers/bools; arrays + object values concatenated; nulls skipped).
    fn extract_text(&self, document: &ProximaTree, path: &str) -> Option<String> {
        // Parse the path (add $ prefix if not present for consistency)
        let path_str = if path.starts_with('$') {
            path.to_string()
        } else {
            format!("$.{}", path)
        };

        let json_doc = JsonValue::Object(proxima_tree_to_json_map(document).into_iter().collect());
        let result = json_doc.path(&path_str).ok()?;

        let text = Self::json_value_to_text(&result);
        if text.is_empty() { None } else { Some(text) }
    }

    /// Flatten a jsonpath result node to whitespace-joined indexable text.
    fn json_value_to_text(value: &JsonValue) -> String {
        match value {
            JsonValue::String(s) => s.clone(),
            JsonValue::Number(n) => n.to_string(),
            JsonValue::Bool(b) => b.to_string(),
            JsonValue::Array(arr) => arr
                .iter()
                .map(Self::json_value_to_text)
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(" "),
            JsonValue::Object(obj) => obj
                .values()
                .map(Self::json_value_to_text)
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(" "),
            JsonValue::Null => String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proximadb_data_model::ProximaValue;
    use proximadb_records::ProximaTreeNode;

    fn make_doc(fields: Vec<(&str, &str)>) -> ProximaTree {
        fields
            .into_iter()
            .map(|(k, v)| {
                (
                    k.to_string(),
                    ProximaTreeNode::Value(ProximaValue::String(v.to_string())),
                )
            })
            .collect()
    }

    #[test]
    fn test_fulltext_index_new() {
        let index = FullTextIndex::new("test_collection");
        assert!(index.is_ok());
    }

    #[test]
    fn test_persistent_index_survives_reopen() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path();

        // Phase 1: create index with title field, insert document, commit
        {
            let mut idx = FullTextIndex::new_persistent("coll1", data_dir).unwrap();
            idx.add_field("title").unwrap();
            let doc = make_doc(vec![("title", "hello world rust programming")]);
            idx.index_document("doc1", &doc).unwrap();
            idx.commit().unwrap();
        }

        // Phase 2: reopen the same directory — data must still be searchable
        {
            let mut idx = FullTextIndex::new_persistent("coll1", data_dir).unwrap();
            // "title" field already exists in the reopened schema
            idx.add_field("title").unwrap();
            // Reload reader to pick up committed segments from disk
            idx.reader.reload().unwrap();
            let results = idx.search("rust", 10).unwrap();
            assert_eq!(results.len(), 1, "Expected doc1 to survive reopen");
            assert_eq!(results[0].0, "doc1");
        }
    }

    #[test]
    fn test_in_memory_index_basic_search() {
        let mut idx = FullTextIndex::new("test").unwrap();
        idx.add_field("body").unwrap();
        let doc = make_doc(vec![("body", "the quick brown fox")]);
        idx.index_document("d1", &doc).unwrap();
        idx.commit().unwrap();
        // Force reader to see committed segments (OnCommitWithDelay may not be instant)
        idx.reader.reload().unwrap();

        let results = idx.search("quick", 5).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, "d1");
    }

    #[test]
    fn natural_language_query_treats_punctuation_as_text() {
        let mut idx = FullTextIndex::new("test").unwrap();
        idx.add_field("title").unwrap();
        idx.add_field("body").unwrap();
        idx.index_document(
            "d1",
            &make_doc(vec![(
                "title",
                "Bugs and drugs in pork Yersinia and Ractopamine",
            )]),
        )
        .unwrap();
        idx.commit().unwrap();
        idx.reader.reload().unwrap();

        let results = idx
            .search_with_mode(
                "Bugs & Drugs in Pork: Yersinia and Ractopamine",
                10,
                LexicalQueryMode::NaturalLanguage,
            )
            .unwrap();

        assert_eq!(results.first().map(|result| result.0.as_str()), Some("d1"));
    }

    #[test]
    fn advanced_syntax_is_explicit_and_field_aware() {
        let mut idx = FullTextIndex::new("test").unwrap();
        idx.add_field("title").unwrap();
        idx.add_field("body").unwrap();
        idx.index_document(
            "title-hit",
            &make_doc(vec![("title", "needle"), ("body", "plain")]),
        )
        .unwrap();
        idx.index_document(
            "body-hit",
            &make_doc(vec![("title", "plain"), ("body", "title needle")]),
        )
        .unwrap();
        idx.commit().unwrap();
        idx.reader.reload().unwrap();

        let natural = idx
            .search_with_mode("title:needle", 10, LexicalQueryMode::NaturalLanguage)
            .unwrap();
        let advanced = idx
            .search_with_mode("title:needle", 10, LexicalQueryMode::AdvancedSyntax)
            .unwrap();

        assert_eq!(natural.len(), 2, "natural text must not select a field");
        assert_eq!(advanced.len(), 1);
        assert_eq!(advanced[0].0, "title-hit");
        assert!(
            idx.search_with_mode("title:", 10, LexicalQueryMode::AdvancedSyntax)
                .is_err(),
            "malformed advanced syntax must fail loudly"
        );
    }

    #[test]
    fn writer_is_lazily_allocated_on_first_write() {
        let mut idx = FullTextIndex::new("lazy_test").unwrap();
        assert!(!idx.has_writer(), "new index must not allocate a writer");

        // Adding fields, committing with no writes, and searching must stay writer-free.
        idx.add_field("title").unwrap();
        idx.commit().unwrap();
        assert!(idx.search("anything", 5).unwrap().is_empty());
        assert!(
            !idx.has_writer(),
            "read-only / idle index must not allocate a writer before first write"
        );

        // First write allocates the writer lazily.
        idx.index_document("d1", &make_doc(vec![("title", "lazy writer works")]))
            .unwrap();
        assert!(idx.has_writer(), "first write must initialize the writer");
        idx.commit().unwrap();
        idx.reader.reload().unwrap();

        let results = idx.search("lazy", 5).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, "d1");
    }

    #[test]
    fn add_field_preserves_committed_documents_in_memory() {
        let mut idx = FullTextIndex::new("mem_preserve").unwrap();
        idx.add_field("title").unwrap();
        idx.index_document("d1", &make_doc(vec![("title", "rust systems database")]))
            .unwrap();
        idx.commit().unwrap();

        // Adding a second field must preserve the previously committed document.
        idx.add_field("body").unwrap();
        assert!(
            !idx.has_writer(),
            "migration writer should be dropped once migration commits"
        );

        let before_new_write = idx.search("systems", 5).unwrap();
        assert_eq!(before_new_write.len(), 1);
        assert_eq!(before_new_write[0].0, "d1");

        // New documents can use both old and newly added fields.
        idx.index_document(
            "d2",
            &make_doc(vec![("title", "vector"), ("body", "columnar storage")]),
        )
        .unwrap();
        idx.commit().unwrap();
        idx.reader.reload().unwrap();

        assert_eq!(idx.search("systems", 5).unwrap()[0].0, "d1");
        assert_eq!(idx.search("columnar", 5).unwrap()[0].0, "d2");
    }

    #[test]
    fn add_field_preserves_committed_documents_persistent_and_legacy_mixed_safe() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path();

        // Phase 1: commit a doc under "title", then extend schema with "body".
        {
            let mut idx = FullTextIndex::new_persistent("pers_preserve", data_dir).unwrap();
            assert!(!idx.has_writer());
            idx.add_field("title").unwrap();
            idx.index_document("doc1", &make_doc(vec![("title", "quantum search engine")]))
                .unwrap();
            idx.commit().unwrap();

            idx.add_field("body").unwrap();
            let hits = idx.search("quantum", 5).unwrap();
            assert_eq!(hits.len(), 1, "doc1 must survive persistent add_field");
            assert_eq!(hits[0].0, "doc1");

            idx.index_document(
                "doc2",
                &make_doc(vec![("title", "nova"), ("body", "ranged parquet")]),
            )
            .unwrap();
            idx.commit().unwrap();
        }

        // Phase 2: reopen and verify both docs + lazy writer on read-only open.
        {
            let mut idx = FullTextIndex::new_persistent("pers_preserve", data_dir).unwrap();
            assert!(
                !idx.has_writer(),
                "reopened index must not allocate a writer"
            );
            idx.add_field("title").unwrap();
            idx.add_field("body").unwrap();
            assert!(!idx.has_writer());
            idx.reader.reload().unwrap();

            assert_eq!(idx.search("quantum", 5).unwrap()[0].0, "doc1");
            assert_eq!(idx.search("parquet", 5).unwrap()[0].0, "doc2");
        }

        // Phase 3: legacy on-disk index with TEXT-only (non-STORED) field must
        // migrate gracefully on add_field() without panicking or failing.
        let legacy_dir = data_dir.join("fulltext").join("legacy_coll");
        std::fs::create_dir_all(&legacy_dir).unwrap();
        {
            let mut sb = Schema::builder();
            let id_f = sb.add_text_field("_id", STORED);
            let title_f = sb.add_text_field("title", TEXT); // legacy: NOT STORED
            let legacy_schema = sb.build();
            let legacy_index = Index::create_in_dir(&legacy_dir, legacy_schema).unwrap();
            let mut w = legacy_index.writer(DEFAULT_WRITER_MEMORY_BUDGET).unwrap();
            let mut d = TantivyDocument::default();
            d.add_text(id_f, "legacy-1");
            d.add_text(title_f, "old unstored text");
            w.add_document(d).unwrap();
            w.commit().unwrap();
        }
        let mut reopened = FullTextIndex::new_persistent("legacy_coll", data_dir).unwrap();
        reopened.add_field("title").unwrap();
        reopened
            .add_field("body")
            .expect("legacy non-STORED index must migrate without error");
        reopened
            .index_document("new-1", &make_doc(vec![("body", "migrated fresh body")]))
            .unwrap();
        reopened.commit().unwrap();
        reopened.reader.reload().unwrap();
        assert_eq!(reopened.search("migrated", 5).unwrap()[0].0, "new-1");

        // Verify no leftover .migrating.* or .backup.* directories remain.
        let fulltext_parent = data_dir.join("fulltext");
        for entry in std::fs::read_dir(&fulltext_parent).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(
                !name.contains(".migrating.") && !name.contains(".backup."),
                "unexpected leftover staging/backup directory: {name}"
            );
        }
    }

    #[test]
    fn add_field_flushes_and_preserves_uncommitted_writes() {
        // In-memory: index without calling commit(), then add_field().
        let mut mem_idx = FullTextIndex::new("uncommitted_mem").unwrap();
        mem_idx.add_field("title").unwrap();
        mem_idx
            .index_document(
                "uncommitted-1",
                &make_doc(vec![("title", "buffered before schema change")]),
            )
            .unwrap();
        // Deliberately do NOT call mem_idx.commit() before add_field().
        mem_idx.add_field("body").unwrap();
        let mem_hits = mem_idx.search("buffered", 5).unwrap();
        assert_eq!(
            mem_hits.len(),
            1,
            "uncommitted document must be flushed and preserved by add_field()"
        );
        assert_eq!(mem_hits[0].0, "uncommitted-1");

        // Persistent: same check + verify surviving reopen and clean staging swap.
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path();
        {
            let mut pers_idx = FullTextIndex::new_persistent("uncommitted_pers", data_dir).unwrap();
            pers_idx.add_field("title").unwrap();
            pers_idx
                .index_document(
                    "uncommitted-p1",
                    &make_doc(vec![("title", "persistent buffered write")]),
                )
                .unwrap();
            pers_idx.add_field("body").unwrap();
            assert_eq!(
                pers_idx.search("buffered", 5).unwrap()[0].0,
                "uncommitted-p1"
            );
        }
        {
            let mut reopened = FullTextIndex::new_persistent("uncommitted_pers", data_dir).unwrap();
            reopened.add_field("title").unwrap();
            reopened.add_field("body").unwrap();
            reopened.reader.reload().unwrap();
            assert_eq!(
                reopened.search("buffered", 5).unwrap()[0].0,
                "uncommitted-p1"
            );
        }
        let migration_root = data_dir.join("fulltext").join(MIGRATION_WORKSPACE_DIR);
        if migration_root.is_dir() {
            assert_eq!(
                std::fs::read_dir(&migration_root).unwrap().count(),
                0,
                "unexpected leftover staging/backup directory in migration workspace"
            );
        }
    }

    #[test]
    fn new_persistent_recovers_from_interrupted_add_field_swap() {
        // Case 1: Crash between `rename(dir, backup)` and `rename(staging, dir)`
        // with an incomplete staging dir and a valid backup dir in `.proximadb_migrations`.
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path();
        let fulltext_parent = data_dir.join("fulltext");
        let migration_root = fulltext_parent.join(MIGRATION_WORKSPACE_DIR);
        let live_dir = fulltext_parent.join("crash_recovery");

        {
            let mut idx = FullTextIndex::new_persistent("crash_recovery", data_dir).unwrap();
            idx.add_field("title").unwrap();
            idx.index_document("doc-1", &make_doc(vec![("title", "crash safe recovery")]))
                .unwrap();
            idx.commit().unwrap();
        }

        std::fs::create_dir_all(&migration_root).unwrap();
        let backup_dir = migration_root.join("crash_recovery.backup.99999.1");
        let corrupt_staging_dir = migration_root.join("crash_recovery.migrating.99999.1");
        std::fs::rename(&live_dir, &backup_dir).unwrap();
        std::fs::create_dir_all(&corrupt_staging_dir).unwrap();
        assert!(!live_dir.exists());

        {
            let mut recovered = FullTextIndex::new_persistent("crash_recovery", data_dir).unwrap();
            recovered.add_field("title").unwrap();
            recovered.reader.reload().unwrap();
            let hits = recovered.search("recovery", 5).unwrap();
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].0, "doc-1");
        }
        assert!(live_dir.is_dir());
        assert_eq!(
            std::fs::read_dir(&migration_root).unwrap().count(),
            0,
            "orphaned migration artifacts must be cleaned up"
        );

        // Case 2: Valid staging sibling only (no backup) restores cleanly when live dir is absent.
        let staging_only = migration_root.join("crash_recovery.migrating.99999.2");
        std::fs::rename(&live_dir, &staging_only).unwrap();
        assert!(!live_dir.exists());

        {
            let mut recovered = FullTextIndex::new_persistent("crash_recovery", data_dir).unwrap();
            recovered.add_field("title").unwrap();
            recovered.reader.reload().unwrap();
            let hits = recovered.search("recovery", 5).unwrap();
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].0, "doc-1");
        }
        assert!(live_dir.is_dir());
        assert!(!staging_only.exists());
    }

    #[test]
    fn recovery_isolates_prefix_colliding_collections_and_orders_seq_numerically() {
        // Verify strict numeric parsing and numeric seq ordering (seq=10 > seq=9).
        assert_eq!(
            parse_migration_dir_name("docs.backup.42.10", "docs.backup."),
            Some((42, 10))
        );
        assert_eq!(
            parse_migration_dir_name("docs.backup.1", "docs.backup."),
            None
        );
        assert_eq!(
            parse_migration_dir_name("docs.backup.v1.2", "docs.backup."),
            None
        );
        assert_eq!(
            parse_migration_dir_name("docs.backup.1.2.3", "docs.backup."),
            None
        );

        let same_time = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        let mut candidates = vec![
            MigrationCandidate {
                modified: same_time,
                pid: 1234,
                seq: 9,
                path: std::path::PathBuf::from("docs.backup.1234.9"),
            },
            MigrationCandidate {
                modified: same_time,
                pid: 1234,
                seq: 10,
                path: std::path::PathBuf::from("docs.backup.1234.10"),
            },
        ];
        sort_migration_candidates(&mut candidates);
        assert_eq!(
            candidates[0].seq, 10,
            "numeric seq=10 must outrank seq=9 on equal mtime"
        );

        // Prefix-colliding user collections (`docs.backup.123.456`, `docs.backup.1`, `docs2`)
        // must never be hijacked when `docs` is absent nor deleted when `docs` is present.
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path();

        for (coll, marker) in [
            ("docs.backup.123.456", "alpha"),
            ("docs.backup.1", "beta"),
            ("docs2", "gamma"),
        ] {
            let mut idx = FullTextIndex::new_persistent(coll, data_dir).unwrap();
            idx.add_field("title").unwrap();
            idx.index_document(coll, &make_doc(vec![("title", marker)]))
                .unwrap();
            idx.commit().unwrap();
        }

        // Open `docs` when `docs` does not exist yet (live_valid == false).
        {
            let mut docs = FullTextIndex::new_persistent("docs", data_dir).unwrap();
            docs.add_field("title").unwrap();
            docs.reader.reload().unwrap();
            assert!(
                docs.search("alpha", 5).unwrap().is_empty(),
                "must not hijack docs.backup.123.456"
            );
            docs.index_document("docs-1", &make_doc(vec![("title", "delta")]))
                .unwrap();
            docs.commit().unwrap();
        }

        // Reopen `docs` when `docs` is live and valid (live_valid == true).
        {
            let mut docs = FullTextIndex::new_persistent("docs", data_dir).unwrap();
            docs.add_field("title").unwrap();
            docs.reader.reload().unwrap();
            assert_eq!(docs.search("delta", 5).unwrap()[0].0, "docs-1");
        }

        // All three sibling user collections must still exist intact with their documents.
        for (coll, marker) in [
            ("docs.backup.123.456", "alpha"),
            ("docs.backup.1", "beta"),
            ("docs2", "gamma"),
        ] {
            let mut idx = FullTextIndex::new_persistent(coll, data_dir).unwrap();
            idx.add_field("title").unwrap();
            idx.reader.reload().unwrap();
            let hits = idx.search(marker, 5).unwrap();
            assert_eq!(hits.len(), 1, "collection {coll} must remain intact");
            assert_eq!(hits[0].0, coll);
        }
    }
}
