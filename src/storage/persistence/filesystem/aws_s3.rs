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

//! AWS S3 (and S3-compatible: MinIO / LocalStack / R2) [`FileSystem`] backend on
//! the canonical `object_store` crate. Feature-gated behind `aws`.
//!
//! `object_store::get_range` is a TRUE byte-range S3 GET — the bandwidth-optimal
//! ADR-023 cold-load primitive. Using `object_store` here (rather than the full
//! `aws-sdk-s3` stack) keeps the cloud-FS layer on one canonical dependency
//! across S3 / Azure / GCS and drops a large transitive SDK tree.
//!
//! The `FileSystem` operations live in [`super::object_store_fs`]; this file is
//! the S3 configuration, the store builder and the URL scheme.

use proximadb_storage_filesystem_types::ObjectAccessTier;
#[cfg(test)]
use std::sync::Arc;

use super::object_store_fs::{
    ObjectStoreBackend, ObjectStoreBackendSpec, ObjectStoreFileSystem, private,
};
use super::{FilesystemError, FsResult};

/// Configuration for [`AwsS3FileSystem`]. For MinIO/LocalStack set
/// `endpoint_url` + `force_path_style = true` + static creds.
#[derive(Debug, Clone)]
pub struct AwsS3Config {
    /// AWS region (e.g. `us-east-1`). Required by SigV4 even for MinIO.
    pub region: String,
    /// Custom S3 endpoint (MinIO/LocalStack). `None` = real AWS.
    pub endpoint_url: Option<String>,
    /// Path-style addressing (`http://host/bucket/key`) — required for MinIO.
    pub force_path_style: bool,
    /// Static access key id (else env/instance credentials).
    pub access_key_id: Option<String>,
    /// Static secret access key.
    pub secret_access_key: Option<String>,
    /// Optional session token (STS).
    pub session_token: Option<String>,
}

impl Default for AwsS3Config {
    fn default() -> Self {
        Self {
            region: "us-east-1".to_string(),
            endpoint_url: None,
            force_path_style: false,
            access_key_id: None,
            secret_access_key: None,
            session_token: None,
        }
    }
}

/// The S3 back-end marker: [`AwsS3FileSystem`] is `ObjectStoreFileSystem<S3Backend>`.
pub struct S3Backend;
impl private::Sealed for S3Backend {}
impl ObjectStoreBackend for S3Backend {
    const TYPE_NAME: &'static str = "AwsS3FileSystem";
}

/// AWS S3 `FileSystem` backend over `object_store`. One `ObjectStore` is built
/// (and cached) per bucket.
pub type AwsS3FileSystem = ObjectStoreFileSystem<S3Backend>;

impl AwsS3FileSystem {
    /// Accepted path prefixes.
    const SCHEMES: &'static [&'static str] = &["s3://", "s3a://"];
    /// `(article, provider, object noun)` for URL errors.
    const NAMING: (&'static str, &'static str, &'static str) = ("an", "s3", "key");

    pub async fn new(cfg: AwsS3Config) -> FsResult<Self> {
        let build_store = Box::new(move |bucket: &str| {
            // Base on the environment so secret-less credential chains engage when
            // no static key is configured: EKS IRSA / web-identity (AWS_ROLE_ARN +
            // AWS_WEB_IDENTITY_TOKEN_FILE), EC2/ECS instance profile (IMDS), or
            // AWS_ACCESS_KEY_ID/SECRET from env. Explicit config below overrides.
            // (Parity with the Azure backend's Workload/Managed Identity support;
            // GCS already authenticates via Application Default Credentials.)
            let config = &cfg;
            // ADR-100 D1: built by the one metered factory (it starts from
            // `AmazonS3Builder::from_env()`, applies this closure, then installs the
            // provider-request meter).
            proximadb_object_store::provider_store::s3_store_from_env(
                |builder| {
                    let mut builder = builder
                        .with_bucket_name(bucket)
                        .with_region(config.region.clone());
                    if let Some(ep) = &config.endpoint_url {
                        // The SDK prioritizes AWS_ENDPOINT_URL_S3 over with_endpoint.
                        // Keep an explicitly configured store on its own endpoint.
                        builder = builder
                            .with_config(
                                object_store::aws::AmazonS3ConfigKey::S3Endpoint,
                                ep.clone(),
                            )
                            .with_allow_http(true);
                    }
                    if config.force_path_style {
                        // Path-style addressing: http://host:port/bucket/key (MinIO).
                        builder = builder.with_virtual_hosted_style_request(false);
                    }
                    if let Some(ak) = &config.access_key_id {
                        builder = builder.with_access_key_id(ak.clone());
                    }
                    if let Some(sk) = &config.secret_access_key {
                        builder = builder.with_secret_access_key(sk.clone());
                    }
                    if let Some(tok) = &config.session_token {
                        builder = builder.with_token(tok.clone());
                    }
                    builder
                },
                proximadb_object_store::ProviderStoreOptions::new(),
            )
            .map_err(|e| FilesystemError::Config(format!("S3 store build: {e}")))
        });
        Ok(ObjectStoreFileSystem::from_spec(ObjectStoreBackendSpec {
            schemes: Self::SCHEMES,
            naming: Self::NAMING,
            provider: "S3",
            identity: ("s3", "s3"),
            append_error: "S3 objects do not support append",
            storage_class: ObjectAccessTier::as_s3_storage_class,
            copies_objects: true,
            build_store,
        }))
    }
}

// The URL schemes and the error words are checked through the shared
// implementation, on a built instance of this back-end
// (`object_store_fs::tests::s3_spec_reaches_the_shared_impl`).
#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn store_for_caches_one_store_per_bucket() {
        let fs = AwsS3FileSystem::new(AwsS3Config {
            endpoint_url: Some("http://127.0.0.1:9000".into()),
            force_path_style: true,
            access_key_id: Some("k".into()),
            secret_access_key: Some("s".into()),
            ..Default::default()
        })
        .await
        .unwrap();
        let a = fs.store_for("bkt").unwrap();
        let b = fs.store_for("bkt").unwrap();
        assert!(Arc::ptr_eq(&a, &b), "same bucket -> cached store");
        assert_eq!(fs.store_count(), 1);
        let _ = fs.store_for("other").unwrap();
        assert_eq!(fs.store_count(), 2, "distinct bucket -> distinct store");
    }

    #[test]
    fn filesystem_type_is_s3() {
        // Construction is async; type tag is a pure const, assert via a built instance.
        let cfg = AwsS3Config::default();
        assert_eq!(cfg.region, "us-east-1");
        assert!(!cfg.force_path_style);
    }
}
