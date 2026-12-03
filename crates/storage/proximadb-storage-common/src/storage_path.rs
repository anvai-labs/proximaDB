/// Storage path utilities for consistent path construction across all engines
///
/// # Multi-Tenant Storage Isolation
///
/// All path construction methods support optional `tenant_id` for multi-tenant isolation:
///
/// - **Single-tenant** (tenant_id=None): `{base_url}/{collection_id}/...`
/// - **Multi-tenant** (tenant_id=Some): `{base_url}/tenants/{tenant_id}/{collection_id}/...`
///
/// The "tenants/" prefix is used to clearly separate tenant-isolated data from shared resources.
pub struct StoragePath;

impl StoragePath {
    /// Builds the tenant prefix for a path
    /// Returns "{base_url}/tenants/{tenant_id}" if tenant_id is provided, otherwise just "{base_url}"
    #[inline]
    fn tenant_prefix(base_url: &str, tenant_id: Option<&str>) -> String {
        match tenant_id {
            Some(tid) if !tid.is_empty() => format!("{}/tenants/{}", base_url, tid),
            _ => base_url.to_string(),
        }
    }

    /// Constructs the data directory path for a collection (tenant-aware)
    ///
    /// # Format
    /// - Single-tenant: `{base_url}/{collection_id}/data`
    /// - Multi-tenant: `{base_url}/tenants/{tenant_id}/{collection_id}/data`
    ///
    /// This is the standard location where all storage engines should store their data files.
    /// Using this helper ensures consistency across SST, NOVA, NOVA, SWIFT, RAPTOR, and HELIX engines.
    ///
    /// # Arguments
    /// * `base_url` - The base storage URL (e.g., "file:///path/to/storage" or "s3://bucket/path")
    /// * `tenant_id` - Optional tenant ID for multi-tenant isolation
    /// * `collection_id` - The collection identifier
    ///
    /// # Returns
    /// The full path to the collection's data directory
    pub fn collection_data_path_with_tenant(
        base_url: &str,
        tenant_id: Option<&str>,
        collection_id: &str,
    ) -> String {
        format!(
            "{}/{}/data",
            Self::tenant_prefix(base_url, tenant_id),
            collection_id
        )
    }

    /// Constructs the data directory path for a collection (single-tenant, backward compatible)
    /// Format: {base_url}/{collection_id}/data
    pub fn collection_data_path(base_url: &str, collection_id: &str) -> String {
        Self::collection_data_path_with_tenant(base_url, None, collection_id)
    }

    /// Constructs the WAL directory path for a collection (tenant-aware)
    /// Format: {base_url}/[tenants/{tenant_id}/]{collection_id}/wal
    pub fn collection_wal_path_with_tenant(
        base_url: &str,
        tenant_id: Option<&str>,
        collection_id: &str,
    ) -> String {
        format!(
            "{}/{}/wal",
            Self::tenant_prefix(base_url, tenant_id),
            collection_id
        )
    }

    /// Constructs the WAL directory path for a collection (single-tenant)
    /// Format: {base_url}/{collection_id}/wal
    pub fn collection_wal_path(base_url: &str, collection_id: &str) -> String {
        Self::collection_wal_path_with_tenant(base_url, None, collection_id)
    }

    /// Constructs the index directory path for a collection (tenant-aware)
    /// Format: {base_url}/[tenants/{tenant_id}/]{collection_id}/indexes
    pub fn collection_index_path_with_tenant(
        base_url: &str,
        tenant_id: Option<&str>,
        collection_id: &str,
    ) -> String {
        format!(
            "{}/{}/indexes",
            Self::tenant_prefix(base_url, tenant_id),
            collection_id
        )
    }

    /// Constructs the index directory path for a collection (single-tenant)
    /// Format: {base_url}/{collection_id}/indexes
    pub fn collection_index_path(base_url: &str, collection_id: &str) -> String {
        Self::collection_index_path_with_tenant(base_url, None, collection_id)
    }

    /// Constructs the metadata directory path for a collection (tenant-aware)
    /// Format: {base_url}/[tenants/{tenant_id}/]{collection_id}/metadata
    pub fn collection_metadata_path_with_tenant(
        base_url: &str,
        tenant_id: Option<&str>,
        collection_id: &str,
    ) -> String {
        format!(
            "{}/{}/metadata",
            Self::tenant_prefix(base_url, tenant_id),
            collection_id
        )
    }

    /// Constructs the metadata directory path for a collection (single-tenant)
    /// Format: {base_url}/{collection_id}/metadata
    pub fn collection_metadata_path(base_url: &str, collection_id: &str) -> String {
        Self::collection_metadata_path_with_tenant(base_url, None, collection_id)
    }

    /// Constructs the compaction staging directory path (tenant-aware)
    /// Format: {base_url}/[tenants/{tenant_id}/]{collection_id}/compaction_staging
    pub fn collection_compaction_staging_path_with_tenant(
        base_url: &str,
        tenant_id: Option<&str>,
        collection_id: &str,
    ) -> String {
        format!(
            "{}/{}/compaction_staging",
            Self::tenant_prefix(base_url, tenant_id),
            collection_id
        )
    }

    /// Constructs the compaction staging directory path (single-tenant)
    /// Format: {base_url}/{collection_id}/compaction_staging
    pub fn collection_compaction_staging_path(base_url: &str, collection_id: &str) -> String {
        Self::collection_compaction_staging_path_with_tenant(base_url, None, collection_id)
    }

    /// Constructs a file path within the data directory (tenant-aware)
    /// Format: {base_url}/[tenants/{tenant_id}/]{collection_id}/data/{filename}
    pub fn data_file_path_with_tenant(
        base_url: &str,
        tenant_id: Option<&str>,
        collection_id: &str,
        filename: &str,
    ) -> String {
        format!(
            "{}/{}",
            Self::collection_data_path_with_tenant(base_url, tenant_id, collection_id),
            filename
        )
    }

    /// Constructs a file path within the data directory (single-tenant)
    /// Format: {base_url}/{collection_id}/data/{filename}
    pub fn data_file_path(base_url: &str, collection_id: &str, filename: &str) -> String {
        Self::data_file_path_with_tenant(base_url, None, collection_id, filename)
    }

    /// Constructs the tenant root directory path
    /// Format: {base_url}/tenants/{tenant_id}
    pub fn tenant_root_path(base_url: &str, tenant_id: &str) -> String {
        format!("{}/tenants/{}", base_url, tenant_id)
    }

    /// Constructs the tenant collections list directory
    /// Format: {base_url}/tenants/{tenant_id}/_collections
    pub fn tenant_collections_path(base_url: &str, tenant_id: &str) -> String {
        format!("{}/tenants/{}/_collections", base_url, tenant_id)
    }

    /// Helper to find a marker pattern in a path, avoiding false matches with directory names.
    /// Uses rfind to find the last occurrence (closest to end of path).
    fn find_marker(path: &str, marker: &str) -> Option<usize> {
        // Find the last occurrence of the marker
        // The marker should not be part of "tenants" or base path
        let mut search_start = 0;

        // Skip past "tenants" directory if present to avoid false matches
        if let Some(tenants_pos) = path.find("/tenants/") {
            // Look for marker after the tenants/{tenant_id}/ section
            let after_tenants = tenants_pos + "/tenants/".len();
            if let Some(next_slash) = path[after_tenants..].find('/') {
                search_start = after_tenants + next_slash;
            }
        }

        // Search from search_start for the marker
        path[search_start..]
            .rfind(marker)
            .map(|pos| search_start + pos)
    }

    /// Parses a full path to extract base URL, optional tenant ID, and collection ID
    ///
    /// # Supported formats
    /// - Single-tenant: `{base_url}/{collection_id}/data/...` → (base_url, None, collection_id)
    /// - Multi-tenant: `{base_url}/tenants/{tenant_id}/{collection_id}/data/...` → (base_url, Some(tenant_id), collection_id)
    ///
    /// # Returns
    /// Tuple of (base_url, tenant_id, collection_id)
    pub fn parse_collection_path_with_tenant(
        full_path: &str,
    ) -> Option<(String, Option<String>, String)> {
        // Find the data/wal/indexes marker - must be followed by '/' or end of path
        // We use patterns with trailing slash to avoid matching directory names like /data/
        let marker_pos = Self::find_marker(full_path, "/data/")
            .or_else(|| Self::find_marker(full_path, "/wal/"))
            .or_else(|| Self::find_marker(full_path, "/indexes/"))
            .or_else(|| Self::find_marker(full_path, "/metadata/"))
            .or_else(|| Self::find_marker(full_path, "/compaction_staging/"))
            // Also check for markers at end of path (no trailing content)
            .or_else(|| {
                for marker in &[
                    "/data",
                    "/wal",
                    "/indexes",
                    "/metadata",
                    "/compaction_staging",
                ] {
                    if full_path.ends_with(marker) {
                        return Some(full_path.len() - marker.len());
                    }
                }
                None
            })?;

        let base_and_collection = &full_path[..marker_pos];

        // Check for tenant path pattern: .../tenants/{tenant_id}/{collection_id}
        if let Some(tenants_pos) = base_and_collection.find("/tenants/") {
            let after_tenants = &base_and_collection[tenants_pos + "/tenants/".len()..];
            if let Some(slash_pos) = after_tenants.find('/') {
                let tenant_id = &after_tenants[..slash_pos];
                let collection_id = &after_tenants[slash_pos + 1..];
                let base_url = &base_and_collection[..tenants_pos];
                return Some((
                    base_url.to_string(),
                    Some(tenant_id.to_string()),
                    collection_id.to_string(),
                ));
            }
        }

        // Single-tenant pattern: {base_url}/{collection_id}
        if let Some(last_slash) = base_and_collection.rfind('/') {
            let base_url = &base_and_collection[..last_slash];
            let collection_id = &base_and_collection[last_slash + 1..];
            return Some((base_url.to_string(), None, collection_id.to_string()));
        }

        None
    }

    /// Parses a full path to extract the base URL and collection ID (backward compatible)
    /// Expects format: {base_url}/{collection_id}/...
    pub fn parse_collection_path(full_path: &str) -> Option<(String, String)> {
        Self::parse_collection_path_with_tenant(full_path).map(|(base, tenant, collection)| {
            // For backward compatibility, include tenant in base_url if present
            if let Some(tid) = tenant {
                (format!("{}/tenants/{}", base, tid), collection)
            } else {
                (base, collection)
            }
        })
    }

    /// Ensures the path uses forward slashes consistently (important for URLs)
    pub fn normalize_path(path: &str) -> String {
        path.replace('\\', "/")
    }

    /// Inverse of [`tenant_root_path`](Self::tenant_root_path) and of the
    /// `tenants/{tenant_id}` render of [`tenant_prefix`](Self::tenant_prefix):
    /// the tenant a key names, and what follows it. `tenants/{t}` names `t`
    /// with nothing below; `tenants/{t}/{rest}` names `t` and returns `rest`.
    ///
    /// Matches on a segment boundary only: `tenants/{t}` must be followed by
    /// `/` or end there, so `tenants/abcd/x` does not name tenant `abc`. An
    /// empty tenant segment names nobody.
    ///
    /// The builders do not encode a tenant id: a `/` inside one is refused at
    /// the ingress (`validate_request_tenant`), never escaped, so this reads
    /// the segment verbatim.
    pub fn split_tenant_prefix(key: &str) -> Option<(&str, &str)> {
        let rest = strip_segment_prefix(key, "tenants")?;
        let (tenant_id, below) = split_first_segment(rest);
        (!tenant_id.is_empty()).then_some((tenant_id, below))
    }

    /// Inverse of the collection-root composition the collection manager
    /// writes: [`tenant_root_path`](Self::tenant_root_path) (or the raw base
    /// when no tenant was resolved) joined with the collection id, which the
    /// `collection_*_path` builders then append `/data`, `/wal`, `/indexes`
    /// to. `key` is relative to the directory the collection roots are direct
    /// children of.
    ///
    /// * `tenants/{t}/{id}[/{rest}]` → tenant `Some(t)`, collection `id`.
    /// * `{id}[/{rest}]` → tenant `None`, collection `id`.
    ///
    /// `rest` is everything below the root (empty for the bare root). Segment
    /// boundaries only: `tenants/{t}/{id}` must be followed by `/` or end
    /// there, so `{id}` `abc` never claims `abcd/x`. A key that is only
    /// `tenants/{t}` names a tenant and no collection, and returns `None`.
    pub fn split_collection_root(key: &str) -> Option<CollectionRootKey<'_>> {
        // An empty segment (`/x`, `a//x`) is not something any builder here
        // emits: it names nothing, in either branch.
        if has_empty_segment(key) {
            return None;
        }
        // Under `tenants/` the tenant reading is the only one. A key whose
        // tenant segment is empty names nothing; it must NOT fall through and
        // read the literal `tenants` as a tenant-less collection id.
        if let Some(below) = strip_segment_prefix(key, "tenants") {
            let (tenant_id, below) = split_first_segment(below);
            if tenant_id.is_empty() {
                return None;
            }
            let (collection_id, rest) = split_first_segment(below);
            return (!collection_id.is_empty()).then_some(CollectionRootKey {
                tenant_id: Some(tenant_id),
                collection_id,
                rest,
            });
        }
        let (collection_id, rest) = split_first_segment(key);
        (!collection_id.is_empty()).then_some(CollectionRootKey {
            tenant_id: None,
            collection_id,
            rest,
        })
    }
}

/// `true` when `key` has an empty segment: it starts with `/` or contains `//`.
/// A trailing `/` alone is not an empty segment.
fn has_empty_segment(key: &str) -> bool {
    key.starts_with('/') || key.contains("//")
}

/// The collection root a storage key names: the inverse of
/// [`StoragePath::split_collection_root`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CollectionRootKey<'a> {
    /// The tenant the key names under `tenants/`, when it names one. This is
    /// the tenant that was resolved when the collection was created — NOT
    /// established as its owner; the catalog row for `collection_id` records
    /// that.
    pub tenant_id: Option<&'a str>,
    /// The collection id segment — the catalog's `object_id` in decimal for
    /// every collection minted since ADR-031.
    pub collection_id: &'a str,
    /// Everything below the root; empty for the bare root.
    pub rest: &'a str,
}

/// Directory segment used by both the AXIS queue base and event-log files.
pub const EVENT_LOG_DIR: &str = "queue";

/// What an event-log key names, relative to a storage base: the inverse of
/// the writer’s queue URL with the collection's base as `tenants/{tenant}` or
/// the bare location.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EventLogKey<'a> {
    /// The tenant the collection's base names, when it names one.
    pub tenant_id: Option<&'a str>,
    pub collection_id: &'a str,
    /// Everything below `queue/{collection}/`; empty for the directory itself.
    pub rest: &'a str,
}

/// Inverse for a key taken relative to a storage location:
/// `tenants/{tenant}/queue/queue/{collection}[/{rest}]` or
/// `queue/queue/{collection}[/{rest}]`. The queue URL is `{base}/queue` and
/// the files sit under `queue/{collection}/` below it, so the double `queue`
/// is the layout. A base recorded with a trailing slash gives `base//queue`,
/// and the key then carries that one empty segment right before the pair
/// (`tenants/{tenant}//queue/queue/…`): it is read all the same, for the
/// builder itself emits it, and it still names its tenant. `None` for any
/// other empty segment. The key names the tenant when the collection's base
/// does (TD-METERDIR-1 step 12).
pub fn parse_event_log_key(key: &str) -> Option<EventLogKey<'_>> {
    let named_key = key
        .strip_prefix("/tenants/")
        .or_else(|| key.strip_prefix("tenants/"));
    let (tenant_id, below) = match named_key {
        Some(below) => {
            let (tenant, below) = below.split_once('/')?;
            if tenant.is_empty() {
                return None;
            }
            (Some(tenant), below)
        }
        None => (None, key),
    };
    // The empty segment a base with a trailing slash leaves: exactly one.
    let below = below.strip_prefix('/').unwrap_or(below);
    let (collection_id, rest) = parse_bare(below)?;
    Some(EventLogKey {
        tenant_id,
        collection_id,
        rest,
    })
}

/// `queue/queue/{collection}[/{rest}]`, for a base that names no tenant.
fn parse_bare(key: &str) -> Option<(&str, &str)> {
    let below = key
        .strip_prefix(EVENT_LOG_DIR)?
        .strip_prefix('/')?
        .strip_prefix(EVENT_LOG_DIR)?
        .strip_prefix('/')?;
    if below.starts_with('/') {
        return None;
    }
    let (collection_id, rest) = below.split_once('/').unwrap_or((below, ""));
    (!collection_id.is_empty()).then_some((collection_id, rest))
}

/// File name shared by the AXIS persistence writer and the inventory reader.
pub const IVF_INDEX_FILE: &str = "ivf.bin";

/// Read a collection ID or external name from a key at an index persistence root.
pub fn collection_of_index_persist_key(key: &str) -> Option<&str> {
    let (collection, file) = key.split_once('/')?;
    (!collection.is_empty() && file == IVF_INDEX_FILE).then_some(collection)
}

/// Strip `prefix` from `key` when `prefix` ends on a segment boundary, and
/// return what follows (empty when `key` is exactly `prefix`). A trailing
/// `/` on `prefix` is ignored. `prefix` must not be empty.
///
/// `data/abc/x` under `data` gives `abc/x`; `data/abcd/x` under `data/abc`
/// gives `None`, because `abcd` is not the segment `abc`.
pub fn strip_segment_prefix<'a>(key: &'a str, prefix: &str) -> Option<&'a str> {
    let prefix = prefix.trim_end_matches('/');
    if prefix.is_empty() {
        return None;
    }
    let rest = key.strip_prefix(prefix)?;
    match rest.strip_prefix('/') {
        Some(below) => Some(below),
        None if rest.is_empty() => Some(""),
        None => None,
    }
}

/// Split a key into its first segment and what follows. The first segment
/// carries no `/`; the remainder has the separating `/` removed and is empty
/// when the key is one segment.
fn split_first_segment(key: &str) -> (&str, &str) {
    match key.split_once('/') {
        Some((first, rest)) => (first, rest),
        None => (key, ""),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ========== Single-tenant tests (backward compatible) ==========

    #[test]
    fn test_collection_data_path() {
        assert_eq!(
            StoragePath::collection_data_path("file:///storage", "test_collection"),
            "file:///storage/test_collection/data"
        );

        assert_eq!(
            StoragePath::collection_data_path("s3://bucket/path", "my-collection"),
            "s3://bucket/path/my-collection/data"
        );
    }

    #[test]
    fn test_parse_collection_path() {
        let (base, collection) =
            StoragePath::parse_collection_path("file:///storage/test_collection/data/file.sst")
                .unwrap();
        assert_eq!(base, "file:///storage");
        assert_eq!(collection, "test_collection");
    }

    #[test]
    fn test_data_file_path() {
        assert_eq!(
            StoragePath::data_file_path("file:///storage", "collection1", "level0_001.sst"),
            "file:///storage/collection1/data/level0_001.sst"
        );
    }

    // ========== Multi-tenant tests ==========

    #[test]
    fn test_tenant_data_path() {
        // With tenant
        assert_eq!(
            StoragePath::collection_data_path_with_tenant(
                "file:///storage",
                Some("tenant1"),
                "test_collection"
            ),
            "file:///storage/tenants/tenant1/test_collection/data"
        );

        // Without tenant (None)
        assert_eq!(
            StoragePath::collection_data_path_with_tenant(
                "file:///storage",
                None,
                "test_collection"
            ),
            "file:///storage/test_collection/data"
        );

        // Empty tenant treated as None
        assert_eq!(
            StoragePath::collection_data_path_with_tenant(
                "file:///storage",
                Some(""),
                "test_collection"
            ),
            "file:///storage/test_collection/data"
        );
    }

    #[test]
    fn test_tenant_wal_path() {
        assert_eq!(
            StoragePath::collection_wal_path_with_tenant(
                "s3://bucket",
                Some("acme-corp"),
                "vectors"
            ),
            "s3://bucket/tenants/acme-corp/vectors/wal"
        );
    }

    #[test]
    fn test_tenant_index_path() {
        assert_eq!(
            StoragePath::collection_index_path_with_tenant(
                "file:///data",
                Some("enterprise"),
                "embeddings"
            ),
            "file:///data/tenants/enterprise/embeddings/indexes"
        );
    }

    #[test]
    fn test_tenant_data_file_path() {
        assert_eq!(
            StoragePath::data_file_path_with_tenant(
                "file:///storage",
                Some("tenant-x"),
                "col1",
                "level0.sst"
            ),
            "file:///storage/tenants/tenant-x/col1/data/level0.sst"
        );
    }

    #[test]
    fn test_parse_tenant_path() {
        // Multi-tenant path
        let (base, tenant, collection) = StoragePath::parse_collection_path_with_tenant(
            "file:///storage/tenants/acme-corp/my-collection/data/file.sst",
        )
        .unwrap();
        assert_eq!(base, "file:///storage");
        assert_eq!(tenant, Some("acme-corp".to_string()));
        assert_eq!(collection, "my-collection");

        // Single-tenant path (no tenant)
        let (base, tenant, collection) = StoragePath::parse_collection_path_with_tenant(
            "file:///storage/my-collection/data/file.sst",
        )
        .unwrap();
        assert_eq!(base, "file:///storage");
        assert_eq!(tenant, None);
        assert_eq!(collection, "my-collection");
    }

    #[test]
    fn test_tenant_root_path() {
        assert_eq!(
            StoragePath::tenant_root_path("file:///storage", "customer-123"),
            "file:///storage/tenants/customer-123"
        );
    }

    // ── Inverses (split_tenant_prefix / split_collection_root) ─────────────

    #[test]
    fn split_tenant_prefix_reads_the_tenant_back() {
        let base = "s3://bucket/data";
        // Ids the builders pass through verbatim, including one that merely
        // looks like another's prefix and case variants that must stay apart.
        for tenant in ["abc", "abcd", "a_b", "a.b", "ABC", "abc", "é", "77"] {
            let root = StoragePath::tenant_root_path(base, tenant);
            let rel = root.strip_prefix(&format!("{base}/")).unwrap();
            assert_eq!(StoragePath::split_tenant_prefix(rel), Some((tenant, "")));
            assert_eq!(
                StoragePath::split_tenant_prefix(&format!("{rel}/below/x")),
                Some((tenant, "below/x"))
            );
        }
    }

    #[test]
    fn split_tenant_prefix_matches_on_segment_boundaries_only() {
        // `tenants/abcd/x` does not name tenant `abc`; an empty tenant names nobody.
        assert_eq!(
            StoragePath::split_tenant_prefix("tenants/abcd/x"),
            Some(("abcd", "x"))
        );
        assert_eq!(StoragePath::split_tenant_prefix("tenants//x"), None);
        assert_eq!(StoragePath::split_tenant_prefix("tenants/"), None);
        assert_eq!(StoragePath::split_tenant_prefix("tenants"), None);
        // Not under `tenants/` at all, or only by a byte prefix.
        assert_eq!(StoragePath::split_tenant_prefix("data/abc/x"), None);
        assert_eq!(StoragePath::split_tenant_prefix("tenantsx/abc"), None);
    }

    #[test]
    fn split_collection_root_reads_tenant_and_collection_back() {
        let base = "s3://bucket/data";
        for (tenant, collection) in [
            ("abc", "77"),
            ("abcd", "12345678901234567890"),
            ("a_b", "9"),
            ("ABC", "9"),
            ("é", "9"),
        ] {
            let dir = StoragePath::collection_data_path_with_tenant(base, Some(tenant), collection);
            let rel = &dir[base.len() + 1..];
            assert_eq!(
                StoragePath::split_collection_root(rel),
                Some(CollectionRootKey {
                    tenant_id: Some(tenant),
                    collection_id: collection,
                    rest: "data"
                }),
                "tenant {tenant:?} collection {collection:?}"
            );
            // An object below the root keeps the root and reports the rest.
            assert_eq!(
                StoragePath::split_collection_root(&format!("{rel}/x.pax")),
                Some(CollectionRootKey {
                    tenant_id: Some(tenant),
                    collection_id: collection,
                    rest: "data/x.pax"
                })
            );
        }
        // No tenant resolved at create: the root is the bare id under the base.
        let dir = StoragePath::collection_wal_path(base, "77");
        let rel = &dir[base.len() + 1..];
        assert_eq!(
            StoragePath::split_collection_root(rel),
            Some(CollectionRootKey {
                tenant_id: None,
                collection_id: "77",
                rest: "wal"
            })
        );
    }

    #[test]
    fn split_collection_root_matches_on_segment_boundaries_only() {
        // Collection `abc` must not claim `abcd/x`.
        let abc = StoragePath::split_collection_root("tenants/t/abc/x").unwrap();
        let abcd = StoragePath::split_collection_root("tenants/t/abcd/x").unwrap();
        assert_eq!(abc.collection_id, "abc");
        assert_eq!(abcd.collection_id, "abcd");
        assert_eq!(
            strip_segment_prefix("tenants/t/abcd/x", "tenants/t/abc"),
            None
        );
        // A tenant with no collection below it, and empty segments, name none.
        assert_eq!(StoragePath::split_collection_root("tenants/t"), None);
        assert_eq!(StoragePath::split_collection_root("tenants/t/"), None);
        assert_eq!(StoragePath::split_collection_root(""), None);
        assert_eq!(StoragePath::split_collection_root("/x"), None);
        // An empty tenant segment under `tenants/` must not fall through to the
        // tenant-less reading and claim the literal `tenants` as a collection id.
        assert_eq!(StoragePath::split_collection_root("tenants//x"), None);
        assert_eq!(StoragePath::split_collection_root("tenants/"), None);
        assert_eq!(StoragePath::split_collection_root("77//x"), None);
    }

    /// FINDING, pinned rather than hidden: `StoragePath` does not encode an
    /// id, so two different `(tenant, collection)` pairs that each carry a `/`
    /// build the SAME key, and the inverse cannot tell them apart. It reads
    /// the first two segments. Nothing in this crate stops that; the ingress
    /// guard does (`proximadb_tenant::validate_request_tenant` rejects `/` in
    /// a tenant, and a collection id is a decimal `object_id`). If `StoragePath`
    /// ever starts escaping ids, this test must change with it.
    #[test]
    fn finding_storage_path_is_not_injective_for_ids_containing_a_separator() {
        let base = "s3://bucket/data";
        let slashed_tenant = StoragePath::collection_data_path_with_tenant(base, Some("a/b"), "77");
        let slashed_collection =
            StoragePath::collection_data_path_with_tenant(base, Some("a"), "b/77");
        assert_eq!(slashed_tenant, slashed_collection);
        // Both read back as tenant `a`, collection `b` — and so does an object
        // stored below the honest root of (`a`, `b`).
        assert_eq!(
            StoragePath::split_collection_root("tenants/a/b/77/data"),
            Some(CollectionRootKey {
                tenant_id: Some("a"),
                collection_id: "b",
                rest: "77/data"
            })
        );
    }

    #[test]
    fn strip_segment_prefix_ignores_a_trailing_slash_and_refuses_an_empty_prefix() {
        assert_eq!(strip_segment_prefix("data/abc/x", "data/"), Some("abc/x"));
        assert_eq!(strip_segment_prefix("data/abc", "data"), Some("abc"));
        assert_eq!(strip_segment_prefix("data/abc", "data/abc"), Some(""));
        assert_eq!(strip_segment_prefix("data/abc", "data/abc/"), Some(""));
        assert_eq!(strip_segment_prefix("data/abcd", "data/abc"), None);
        assert_eq!(strip_segment_prefix("dataabc", "data"), None);
        assert_eq!(strip_segment_prefix("data/abc", ""), None);
    }

    #[test]
    fn test_tenant_collections_path() {
        assert_eq!(
            StoragePath::tenant_collections_path("s3://bucket", "org-456"),
            "s3://bucket/tenants/org-456/_collections"
        );
    }

    #[test]
    fn test_parse_various_markers() {
        // Test WAL path parsing
        let (base, tenant, collection) = StoragePath::parse_collection_path_with_tenant(
            "file:///data/tenants/t1/c1/wal/segment.log",
        )
        .unwrap();
        assert_eq!(base, "file:///data");
        assert_eq!(tenant, Some("t1".to_string()));
        assert_eq!(collection, "c1");

        // Test indexes path parsing
        let (base, tenant, collection) = StoragePath::parse_collection_path_with_tenant(
            "s3://bucket/path/my-collection/indexes/hnsw.idx",
        )
        .unwrap();
        assert_eq!(base, "s3://bucket/path");
        assert_eq!(tenant, None);
        assert_eq!(collection, "my-collection");
    }
}
