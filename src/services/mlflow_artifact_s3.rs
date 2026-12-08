//! Tracked-S3 [`ArtifactBackend`] (TD-MLOPS-4 S1-remainder).
//!
//! The SECOND implementation behind the seam — added, not rewritten: the
//! hardened local store (#1891) is untouched and stays the default. This
//! backend rides the platform's object-store plumbing
//! (`ProximaObjectStore`: standard `s3://bucket[/prefix]` URL + AWS_* env
//! credentials, async-native — no blocking to offload, so port rule 2
//! holds by construction). Tenant binding is rule 1: the factory derives
//! an injective per-tenant prefix (the same `<len>/<hex>` encoding as the
//! local layout) and paths never carry tenant identity.
//!
//! Object stores have no real directories: a GET miss falls back to a
//! prefix listing so the port's GET-on-directory-LISTS contract holds,
//! and DELETE is naturally idempotent (S3 semantics).

/// Root segment of every MLflow artifact key under the artifacts URL.
pub const ARTIFACT_ROOT: &str = "mlflow_artifacts_v2";

/// Longest tenant id the artifact key layout accepts, in UTF-8 bytes.
pub const MAX_ARTIFACT_TENANT_ID_BYTES: usize = 64;

/// Why a tenant id cannot become an artifact key prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArtifactTenantError {
    /// The tenant id is empty.
    Empty,
    /// The tenant id is longer than [`MAX_ARTIFACT_TENANT_ID_BYTES`].
    TooLong { bytes: usize },
}

impl std::fmt::Display for ArtifactTenantError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ArtifactTenantError::Empty | ArtifactTenantError::TooLong { .. } => write!(
                f,
                "artifact tenant id must be 1..={MAX_ARTIFACT_TENANT_ID_BYTES} UTF-8 bytes"
            ),
        }
    }
}

/// The per-tenant artifact prefix, relative to the artifacts URL's base:
/// `mlflow_artifacts_v2/{byte length}/{lowercase hex of the UTF-8 bytes}`.
///
/// Injective by construction: the byte length separates roots, so no
/// tenant's prefix is an ancestor of another's, and the hex carries every
/// byte. The same encoding as the local artifact layout. This is the one
/// composer of the prefix; the backend below and the attribution engine's
/// inverse ([`parse_artifact_tenant_prefix`]) both go through it.
pub fn artifact_tenant_prefix(tenant_id: &str) -> Result<String, ArtifactTenantError> {
    if tenant_id.is_empty() {
        return Err(ArtifactTenantError::Empty);
    }
    let bytes = tenant_id.len();
    if bytes > MAX_ARTIFACT_TENANT_ID_BYTES {
        return Err(ArtifactTenantError::TooLong { bytes });
    }
    Ok(format!(
        "{ARTIFACT_ROOT}/{bytes}/{}",
        hex::encode(tenant_id.as_bytes())
    ))
}

/// Inverse of [`artifact_tenant_prefix`]: the tenant an artifact key names
/// (owned: it is recovered from the hex, not copied from the key), and what
/// follows its prefix.
///
/// `mlflow_artifacts_v2/{length}/{hex}[/{rest}]`, where `length` is the
/// byte length of the decoded hex written as plain decimal and `hex` is the
/// lowercase form [`artifact_tenant_prefix`] emits. `None` otherwise: a
/// different root, a missing or non-canonical length, a length that does
/// not match the hex, uppercase hex, an odd or non-hex body, bytes that are
/// not UTF-8, or an empty segment. The key names the tenant in its first
/// three segments and nowhere else (TD-METERDIR-1 step 12).
pub fn parse_artifact_tenant_prefix(key: &str) -> Option<(String, &str)> {
    let below = key.strip_prefix(ARTIFACT_ROOT)?;
    let below = below.strip_prefix('/')?;
    if below.is_empty() || below.starts_with('/') || below.ends_with('/') {
        return None;
    }
    let (length, rest) = below.split_once('/')?;
    let (body, rest) = rest.split_once('/').unwrap_or((rest, ""));
    if rest.starts_with('/') {
        return None;
    }
    let canonical_length = !length.is_empty()
        && length.bytes().all(|b| b.is_ascii_digit())
        && (length.len() == 1 || !length.starts_with('0'));
    if !canonical_length {
        return None;
    }
    let tenant = decode_lower_hex(body)?;
    (tenant.len() == length.parse::<usize>().ok()?).then_some((tenant, rest))
}

/// Decode lowercase hex to the bytes it names, as UTF-8 text — the one form
/// `hex::encode` emits. Uppercase digits, like any other byte outside
/// `0-9a-f`, are refused, as is an odd length or a non-UTF-8 result.
fn decode_lower_hex(text: &str) -> Option<String> {
    fn digit(byte: u8) -> Option<u8> {
        match byte {
            b'0'..=b'9' => Some(byte - b'0'),
            b'a'..=b'f' => Some(byte - b'a' + 10),
            _ => None,
        }
    }
    let bytes = text.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    let (pairs, _odd_rest) = bytes.as_chunks::<2>();
    let decoded = pairs
        .iter()
        .map(|pair| Some(digit(pair[0])? * 16 + digit(pair[1])?))
        .collect::<Option<Vec<u8>>>()?;
    String::from_utf8(decoded).ok()
}

#[cfg(test)]
mod tenant_prefix_tests {
    use super::*;

    /// Every admissible tenant id reads back exactly, and two never encode
    /// to one prefix — including ids that differ only in case or in a
    /// separator, and one that already looks like the encoded form.
    #[test]
    fn artifact_tenant_prefix_round_trips_hostile_ids() {
        let ids = [
            "acme",
            "a/b",
            "a_b",
            "a b",
            ".",
            "..",
            "ABC",
            "abc",
            "é",
            "中",
            "_",
            "4/61636d65",
            "mlflow_artifacts_v2/4/61636d65",
            "-",
            "0",
            "a..b",
        ];
        let mut prefixes = std::collections::HashSet::new();
        for id in ids {
            let prefix = artifact_tenant_prefix(id).unwrap();
            assert_eq!(
                parse_artifact_tenant_prefix(&prefix),
                Some((id.to_string(), "")),
                "{id:?} -> {prefix:?}"
            );
            assert_eq!(
                parse_artifact_tenant_prefix(&format!("{prefix}/exp/run-1/metrics/mlflow.log")),
                Some((id.to_string(), "exp/run-1/metrics/mlflow.log"))
            );
            assert!(prefixes.insert(prefix), "two tenants encode to one prefix");
        }
        assert_eq!(
            artifact_tenant_prefix("acme").unwrap(),
            "mlflow_artifacts_v2/4/61636d65"
        );
        assert_ne!(
            artifact_tenant_prefix("ABC").unwrap(),
            artifact_tenant_prefix("abc").unwrap()
        );
        // A tenant whose hex is a strict prefix of another's does not own an
        // ancestor of it: the length segment keeps them apart.
        let short = artifact_tenant_prefix("a").unwrap();
        let long = artifact_tenant_prefix("ab").unwrap();
        assert!(!long.starts_with(&format!("{short}/")));
        assert_eq!(
            parse_artifact_tenant_prefix(&short),
            Some(("a".to_string(), ""))
        );
    }

    #[test]
    fn artifact_tenant_prefix_refuses_the_empty_and_the_too_long_id() {
        assert_eq!(artifact_tenant_prefix(""), Err(ArtifactTenantError::Empty));
        let fits = "é".repeat(MAX_ARTIFACT_TENANT_ID_BYTES / 2);
        assert_eq!(fits.len(), MAX_ARTIFACT_TENANT_ID_BYTES);
        assert!(artifact_tenant_prefix(&fits).is_ok());
        assert_eq!(
            artifact_tenant_prefix(&format!("{fits}x")),
            Err(ArtifactTenantError::TooLong {
                bytes: MAX_ARTIFACT_TENANT_ID_BYTES + 1
            })
        );
    }

    #[test]
    fn artifact_tenant_prefix_inverse_refuses_what_the_encoder_does_not_write() {
        for none in [
            "",
            "mlflow_artifacts_v2",
            "mlflow_artifacts_v2/",
            "mlflow_artifacts_v2/4",
            "mlflow_artifacts_v2/4/",
            "mlflow_artifacts_v2/4/61636d65/",
            "mlflow_artifacts_v2/4/61636d656", // one hex digit too many
            "mlflow_artifacts_v2/4/61636d",    // one byte too few
            "mlflow_artifacts_v2/04/61636d65", // leading zero
            "mlflow_artifacts_v2/4/61636D65",  // uppercase hex
            "mlflow_artifacts_v2/4/61636g65",  // not hex
            "mlflow_artifacts_v2/4/61636d6",   // odd length
            "mlflow_artifacts_v2/4//x",        // empty body
            "mlflow_artifacts_v2//61636d65",   // empty length
            "mlflow_artifacts_v2/x/61636d65",  // not decimal
            "mlflow_artifacts_v2/+4/61636d65",
            "mlflow_artifacts_v2/2/c3", // not UTF-8
            "mlflow_artifacts_v2/99999999999999999999/61636d65", // length overflows usize on some targets
            "mlflow_artifacts_v3/4/61636d65",
            "mlflow_artifacts_v2x/4/61636d65",
            "data/mlflow_artifacts_v2/4/61636d65",
        ] {
            assert_eq!(parse_artifact_tenant_prefix(none), None, "{none:?}");
        }
        // `length.parse::<usize>()` is the only thing that decides the
        // overflowing case, so it must refuse rather than wrap.
        assert!("99999999999999999999".parse::<usize>().is_err());
    }
}

#[cfg(feature = "aws")]
mod imp {
    use bytes::Bytes;
    use proximadb_catalog::run_store::{
        ArtifactBackend, ArtifactBackendCapabilities, ArtifactBackendContents,
        ArtifactBackendEntry, ArtifactBackendError, ArtifactBackendFactory, ArtifactPath,
    };
    use proximadb_kernel::error::StorageError;
    use proximadb_object_store::ProximaObjectStore;

    fn err(error: StorageError) -> ArtifactBackendError {
        ArtifactBackendError::Internal(error.to_string())
    }

    /// Factory from a tracked-store URL (`s3://bucket[/prefix]`).
    pub struct S3ArtifactBackendFactory {
        url: String,
        /// One client for the process (connection pool + credential chain
        /// are per-URL, not per-request — review MINOR-2). A malformed URL
        /// fails the FIRST backend_for loudly instead of every request.
        store: std::sync::OnceLock<Result<ProximaObjectStore, ArtifactBackendError>>,
    }

    impl S3ArtifactBackendFactory {
        pub fn new(url: impl Into<String>) -> Self {
            Self {
                url: url.into(),
                store: std::sync::OnceLock::new(),
            }
        }

        /// The injective per-tenant prefix (same encoding as the local
        /// layout — byte length separates roots so no tenant's prefix is
        /// an ancestor of another's).
        fn tenant_prefix(tenant_id: &str) -> Result<String, ArtifactBackendError> {
            super::artifact_tenant_prefix(tenant_id)
                .map_err(|e| ArtifactBackendError::Invalid(e.to_string()))
        }
    }

    impl ArtifactBackendFactory for S3ArtifactBackendFactory {
        fn backend_for(
            &self,
            tenant_id: &str,
        ) -> Result<std::sync::Arc<dyn ArtifactBackend>, ArtifactBackendError> {
            let prefix = Self::tenant_prefix(tenant_id)?;
            let store = self
                .store
                .get_or_init(|| ProximaObjectStore::from_url(&self.url).map_err(err))
                .clone()?;
            let base = object_store::path::Path::parse(prefix)
                .map_err(|e| ArtifactBackendError::Internal(format!("tenant prefix: {e}")))?;
            Ok(std::sync::Arc::new(S3ArtifactBackend { store, base }))
        }
    }

    pub struct S3ArtifactBackend {
        store: ProximaObjectStore,
        /// Tenant-scoped prefix inside the bucket (rule 1).
        base: object_store::path::Path,
    }

    impl S3ArtifactBackend {
        fn full(&self, path: &ArtifactPath) -> object_store::path::Path {
            let mut segments: Vec<String> =
                self.base.parts().map(|p| p.as_ref().to_string()).collect();
            segments.extend(path.segments().iter().cloned());
            object_store::path::Path::from_iter(segments)
        }

        /// Direct children under a prefix: object keys are flat, so a
        /// child is the next segment; anything deeper makes it a
        /// directory node.
        async fn children(
            &self,
            prefix: &object_store::path::Path,
        ) -> Result<Vec<ArtifactBackendEntry>, ArtifactBackendError> {
            let metas = self.store.list(Some(prefix)).await.map_err(err)?;
            // `ObjectMeta.location` is the ABSOLUTE key (the URL's base
            // prefix included); ops take caller-relative paths and join
            // internally — slice by the RESOLVED prefix, not the
            // caller-relative one (the misaligned slice returned garbage
            // children like the tenant-length segment).
            let prefix_len = self.store.full_path(prefix).as_ref().len();
            let mut out: std::collections::BTreeMap<String, (bool, u64)> =
                std::collections::BTreeMap::new();
            for meta in metas {
                let raw = &meta.location.as_ref()[prefix_len..];
                // S3 list is a BYTE prefix: a sibling like `…/1` also
                // matches keys under `…/10/…` — require the `/` boundary
                // (review MINOR-1; phantom children otherwise).
                if !raw.is_empty() && !raw.starts_with('/') {
                    continue;
                }
                let rest = raw.trim_start_matches('/');
                if rest.is_empty() {
                    continue;
                }
                match rest.split_once('/') {
                    Some((child, _deeper)) => {
                        out.entry(child.to_string())
                            .and_modify(|(dir, _)| *dir = true)
                            .or_insert((true, 0));
                    }
                    None => {
                        // A file at this level carries its real size
                        // (review MINOR-3); a name also seen as a parent
                        // elsewhere stays a directory.
                        out.entry(rest.to_string())
                            .and_modify(|(_, size)| *size = meta.size)
                            .or_insert((false, meta.size));
                    }
                }
            }
            Ok(out
                .into_iter()
                .map(|(name, (is_dir, size_bytes))| ArtifactBackendEntry {
                    name,
                    is_dir,
                    size_bytes,
                })
                .collect())
        }
    }

    #[async_trait::async_trait]
    impl ArtifactBackend for S3ArtifactBackend {
        fn capabilities(&self) -> ArtifactBackendCapabilities {
            // No symlink/parent-swap semantics — the fs-shaped battery
            // cases do not apply (capability-shaped, per the TD).
            ArtifactBackendCapabilities {
                filesystem_semantics: false,
            }
        }

        async fn put(&self, path: &ArtifactPath, bytes: &[u8]) -> Result<(), ArtifactBackendError> {
            self.store
                .put(&self.full(path), Bytes::copy_from_slice(bytes))
                .await
                .map_err(err)
        }

        async fn get(
            &self,
            path: &ArtifactPath,
        ) -> Result<Option<ArtifactBackendContents>, ArtifactBackendError> {
            let full = self.full(path);
            match self.store.get(&full).await {
                Ok(bytes) => Ok(Some(ArtifactBackendContents::File(bytes.to_vec()))),
                Err(StorageError::NotFound { .. }) => {
                    // Object stores have no directories: a GET miss may be
                    // a prefix — the GET-on-directory-LISTS contract.
                    let children = self.children(&full).await?;
                    if children.is_empty() {
                        Ok(None)
                    } else {
                        Ok(Some(ArtifactBackendContents::Directory(children)))
                    }
                }
                Err(e) => Err(err(e)),
            }
        }

        async fn list(
            &self,
            path: &ArtifactPath,
        ) -> Result<Vec<ArtifactBackendEntry>, ArtifactBackendError> {
            self.children(&self.full(path)).await
        }

        async fn delete(&self, path: &ArtifactPath) -> Result<(), ArtifactBackendError> {
            // TREE delete (review MAJOR-4): consumers (trace cleanup,
            // the bare-root DELETE) rely on recursive removal; a single-
            // key delete would leave the whole subtree behind while
            // reporting success. List every key under the prefix and
            // delete each; an absent prefix deletes nothing (idempotence
            // preserved). The `/` boundary guard skips byte-prefix
            // siblings (the `1` vs `10` shape).
            let full = self.full(path);
            let metas = self.store.list(Some(&full)).await.map_err(err)?;
            let prefix_len = self.store.full_path(&full).as_ref().len();
            for meta in metas {
                let raw = &meta.location.as_ref()[prefix_len..];
                if !raw.is_empty() && !raw.starts_with('/') {
                    continue;
                }
                // meta.location is the ABSOLUTE key; the store joins its
                // base prefix onto caller-relative paths — strip the base
                // or the delete targets a double-prefixed (nonexistent)
                // key and silently no-ops.
                let base = self.store.base().as_ref();
                let absolute = meta.location.as_ref();
                let relative = absolute
                    .strip_prefix(base)
                    .map(|r| r.trim_start_matches('/'))
                    .unwrap_or(absolute);
                let key = object_store::path::Path::parse(relative)
                    .map_err(|e| ArtifactBackendError::Internal(format!("delete key: {e}")))?;
                self.store.delete(&key).await.map_err(err)?;
            }
            // The path itself may ALSO be a plain object.
            self.store.delete(&full).await.map_err(err)
        }
    }
}

#[cfg(feature = "aws")]
pub use imp::{S3ArtifactBackend, S3ArtifactBackendFactory};

#[cfg(not(feature = "aws"))]
mod imp {
    use proximadb_catalog::run_store::ArtifactBackendError;

    /// Feature-off stub: constructing S3 backends fails closed with a
    /// clear, actionable message (the local hardened backend remains the
    /// default — nothing degrades).
    pub struct S3ArtifactBackendFactory;

    impl S3ArtifactBackendFactory {
        pub fn new(_url: impl Into<String>) -> Self {
            Self
        }
    }

    impl proximadb_catalog::run_store::ArtifactBackendFactory for S3ArtifactBackendFactory {
        fn backend_for(
            &self,
            _tenant_id: &str,
        ) -> Result<
            std::sync::Arc<dyn proximadb_catalog::run_store::ArtifactBackend>,
            ArtifactBackendError,
        > {
            Err(ArtifactBackendError::UnsupportedPlatform(
                "the MLflow S3 artifact backend requires building with --features aws \
                 (unset PROXIMADB_MLFLOW_ARTIFACTS_URL to use the hardened local backend)"
                    .to_string(),
            ))
        }
    }
}

#[cfg(not(feature = "aws"))]
pub use imp::S3ArtifactBackendFactory;

#[cfg(all(test, feature = "aws"))]
mod tests {
    use super::*;
    use proximadb_catalog::run_store::conformance_tests::artifact_backend_conformance;

    /// The seam battery against the REAL tracked backend. Gated on
    /// PROXIMADB_MLFLOW_ARTIFACTS_TEST_URL pointing at an S3-compatible
    /// endpoint (CI: the emulator lane's MinIO; local: the dataserver2
    /// MinIO). Skips when unset — never fabricates success.
    #[tokio::test]
    async fn s3_backend_passes_seam_conformance() {
        let Ok(url) = std::env::var("PROXIMADB_MLFLOW_ARTIFACTS_TEST_URL") else {
            eprintln!("skipping: PROXIMADB_MLFLOW_ARTIFACTS_TEST_URL not set");
            return;
        };
        let factory = S3ArtifactBackendFactory::new(url);
        artifact_backend_conformance(&factory).await.unwrap();
    }
}
