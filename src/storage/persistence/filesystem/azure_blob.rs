/*
 * Copyright 2025 ProximaDB
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! Azure Blob Storage [`FileSystem`] backend on the canonical `object_store`
//! crate. Feature-gated behind `azure`.
//!
//! ## Orientation (ADR-036): this is the **Blob endpoint**, not DFS/HNS
//!
//! `MicrosoftAzureBuilder` talks to the **Blob endpoint** (`*.blob.core.windows.net`)
//! with **flat object keys**. The factory registers four schemes for this one
//! backend — `az`/`azure` (canonical) and `adls`/`abfs` (ergonomic aliases) — but
//! all four take the *same* Blob path here (`scheme://container/blob`). The aliases
//! do **not** engage the ADLS Gen2 DFS endpoint (`*.dfs.core.windows.net`), the
//! Hadoop ABFS driver, or Hierarchical Namespace. We deliberately run **flat Blob
//! (HNS-off)**: our workload is flat-key, immutable, ranged-read, so HNS adds
//! per-operation cost with no benefit. The object-storage **cost lever is the
//! access tier** (`x-ms-access-tier`: Hot/Cool/Cold/Archive), set per-PUT from
//! `FileOptions.storage_class` (see [`super::object_store_fs`]) — not the
//! scheme and not the namespace mode.
//!
//! `object_store` is the battle-tested Rust object-store abstraction (Arrow /
//! DataFusion / Delta ecosystem). Unlike the pre-GA `azure_storage_blobs` 0.19
//! (whose ranged streaming GET hangs against Azurite), `object_store::get_range`
//! is a **true byte-range read** — the bandwidth-optimal ADR-023 cold-load
//! primitive — and `with_use_emulator(true)` targets Azurite as well as real
//! Azure / shared-key accounts.
//!
//! The `FileSystem` operations live in [`super::object_store_fs`]; this file is
//! the Azure configuration, the store builder and the URL schemes.

use proximadb_storage_filesystem_types::ObjectAccessTier;
#[cfg(test)]
use std::sync::Arc;

use super::object_store_fs::{
    ObjectStoreBackend, ObjectStoreBackendSpec, ObjectStoreFileSystem, private,
};
use super::{FilesystemError, FsResult};

/// Configuration for [`AzureBlobFileSystem`].
///
/// Auth precedence (delegated to `object_store`'s `MicrosoftAzureBuilder`):
/// 1. `use_emulator` → Azurite (well-known `devstoreaccount1` creds).
/// 2. `access_key` → shared-key (a long-lived secret — least preferred; avoid
///    in cloud where a workload/managed identity is available).
/// 3. `client_id` + `tenant_id` + `federated_token_file` → **AKS Workload
///    Identity** (OIDC federation; no secret material — the recommended posture
///    for the Azure MVP on AKS).
/// 4. `client_id` alone → **user-assigned Managed Identity** (IMDS).
/// 5. none of the above → **system-assigned Managed Identity** (IMDS) — the
///    secret-less default when the pod has an attached identity.
///
/// The identity fields are normally populated from the standard env vars the
/// AKS workload-identity webhook injects (`AZURE_CLIENT_ID` / `AZURE_TENANT_ID`
/// / `AZURE_FEDERATED_TOKEN_FILE`) — see `FilesystemFactory::azure_config_from_env`.
#[derive(Debug, Clone)]
pub struct AzureBlobConfig {
    /// Storage account name (ignored in emulator mode).
    pub account: String,
    /// Shared-key access key (not needed when `use_emulator` or when an
    /// identity is configured).
    pub access_key: Option<String>,
    /// Use the Azurite emulator (object_store fills in the well-known creds + host).
    pub use_emulator: bool,
    /// Optional custom blob endpoint (non-emulator).
    pub endpoint: Option<String>,
    /// AAD client (application/managed-identity) id. With `tenant_id` +
    /// `federated_token_file` selects Workload Identity; alone selects a
    /// user-assigned Managed Identity.
    pub client_id: Option<String>,
    /// AAD tenant id (Workload Identity).
    pub tenant_id: Option<String>,
    /// Path to the projected federated token file (Workload Identity, AKS).
    pub federated_token_file: Option<String>,
}

impl Default for AzureBlobConfig {
    fn default() -> Self {
        Self {
            account: "devstoreaccount1".to_string(),
            access_key: None,
            use_emulator: true,
            endpoint: None,
            client_id: None,
            tenant_id: None,
            federated_token_file: None,
        }
    }
}

/// The Azure Blob back-end marker: [`AzureBlobFileSystem`] is
/// `ObjectStoreFileSystem<AzureBlobBackend>`.
pub struct AzureBlobBackend;
impl private::Sealed for AzureBlobBackend {}
impl ObjectStoreBackend for AzureBlobBackend {
    const TYPE_NAME: &'static str = "AzureBlobFileSystem";
}

/// Azure Blob `FileSystem` backend over `object_store`. One `ObjectStore` is
/// built (and cached) per container.
pub type AzureBlobFileSystem = ObjectStoreFileSystem<AzureBlobBackend>;

impl AzureBlobFileSystem {
    /// Accepted path prefixes.
    const SCHEMES: &'static [&'static str] = &["abfs://", "adls://", "az://", "azure://"];
    /// `(article, provider, object noun)` for URL errors.
    const NAMING: (&'static str, &'static str, &'static str) = ("an", "azure", "blob");

    pub async fn new(cfg: AzureBlobConfig) -> FsResult<Self> {
        let build_store = Box::new(move |container: &str| {
            let config = &cfg;
            // ADR-100 D1: built by the one metered factory.
            proximadb_object_store::provider_store::azure_store(
                |builder| {
                    let mut builder = builder.with_container_name(container);
                    if config.use_emulator {
                        // Azurite speaks plaintext HTTP; allow it ONLY for the emulator.
                        // Real ADLS keeps the object_store default (HTTPS enforced) so MVP
                        // traffic is never downgraded to cleartext.
                        builder = builder.with_allow_http(true).with_use_emulator(true);
                    } else {
                        builder = builder.with_account(config.account.clone());
                        // Shared key (a secret) — only when explicitly supplied.
                        if let Some(key) = &config.access_key {
                            builder = builder.with_access_key(key.clone());
                        }
                        // Secret-less identity. object_store's build() resolves credentials
                        // in this order: access_key → (client_id + tenant_id +
                        // federated_token_file) Workload Identity → client-secret → Azure
                        // CLI → IMDS Managed Identity. Setting just `client_id` selects a
                        // user-assigned MI; setting nothing here leaves the system-assigned
                        // MI (IMDS) as the default — so an AKS pod with an attached identity
                        // needs no secret in config.
                        if let Some(client_id) = &config.client_id {
                            builder = builder.with_client_id(client_id.clone());
                        }
                        if let Some(tenant_id) = &config.tenant_id {
                            builder = builder.with_tenant_id(tenant_id.clone());
                        }
                        if let Some(token_file) = &config.federated_token_file {
                            builder = builder.with_federated_token_file(token_file.clone());
                        }
                        if let Some(ep) = &config.endpoint {
                            builder = builder.with_endpoint(ep.clone());
                        }
                    }
                    builder
                },
                proximadb_object_store::ProviderStoreOptions::new(),
            )
            .map_err(|e| FilesystemError::Config(format!("Azure store build: {e}")))
        });
        Ok(ObjectStoreFileSystem::from_spec(ObjectStoreBackendSpec {
            schemes: Self::SCHEMES,
            naming: Self::NAMING,
            provider: "Azure",
            identity: ("adls", "az"),
            append_error: "block blobs do not support append",
            storage_class: ObjectAccessTier::as_azure_access_tier,
            copies_objects: false,
            build_store,
        }))
    }
}

// The URL schemes and the error words are checked through the shared
// implementation, on a built instance of this back-end
// (`object_store_fs::tests::azure_spec_reaches_the_shared_impl`).
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_default_targets_emulator() {
        let cfg = AzureBlobConfig::default();
        assert_eq!(cfg.account, "devstoreaccount1");
        assert!(cfg.use_emulator);
    }

    #[tokio::test]
    async fn store_for_caches_per_container() {
        let fs = AzureBlobFileSystem::new(AzureBlobConfig::default())
            .await
            .unwrap();
        let a = fs.store_for("c1").unwrap();
        let b = fs.store_for("c1").unwrap();
        assert!(Arc::ptr_eq(&a, &b));
        let _ = fs.store_for("c2").unwrap();
        assert_eq!(fs.store_count(), 2);
    }

    /// Azure-MVP hardening: an AKS Workload Identity config (no shared key,
    /// just client/tenant/federated-token) must build a usable store — proving
    /// ADLS can be reached secret-lessly.
    #[tokio::test]
    async fn store_for_builds_with_workload_identity_no_secret() {
        let cfg = AzureBlobConfig {
            account: "teststorageacct".to_string(),
            access_key: None,
            use_emulator: false,
            endpoint: None,
            client_id: Some("00000000-0000-0000-0000-000000000001".to_string()),
            tenant_id: Some("00000000-0000-0000-0000-000000000002".to_string()),
            federated_token_file: Some(
                "/var/run/secrets/azure/tokens/azure-identity-token".to_string(),
            ),
        };
        let fs = AzureBlobFileSystem::new(cfg).await.unwrap();
        // Builds the credential provider (token file is read lazily per-request,
        // so no file needs to exist here) — i.e. workload identity is wired.
        assert!(fs.store_for("warehouse").is_ok());
    }

    /// A user-assigned Managed Identity config (client_id only, no key) must
    /// also build — the IMDS fallback path.
    #[tokio::test]
    async fn store_for_builds_with_user_assigned_managed_identity() {
        let cfg = AzureBlobConfig {
            account: "teststorageacct".to_string(),
            access_key: None,
            use_emulator: false,
            client_id: Some("00000000-0000-0000-0000-000000000003".to_string()),
            ..Default::default()
        };
        let fs = AzureBlobFileSystem::new(cfg).await.unwrap();
        assert!(fs.store_for("warehouse").is_ok());
    }
}
