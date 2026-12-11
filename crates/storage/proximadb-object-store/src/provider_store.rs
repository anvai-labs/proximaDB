//! ADR-100 D1: the one factory that builds every cloud `ObjectStore`.
//!
//! This file is the only place outside `#[cfg(test)]` code and `tests/` that may
//! construct `AmazonS3Builder`, `MicrosoftAzureBuilder`,
//! `GoogleCloudStorageBuilder`, or call `object_store::parse_url[_opts]` or
//! `with_http_connector`; `scripts/check_provider_store_factory.py` enforces
//! that (it runs in `make work-commit-check` and in CI).
//!
//! Every cloud store it returns:
//! - sends each request through a [`MeteringHttpConnector`] classifying against
//!   the storage endpoint the builder was configured for (D2a: any other
//!   authority is a credential request), and
//! - is wrapped in [`MeterOwnerStore`] so multipart parts spawned inside
//!   `object_store` keep the caller's billing scope (D3).
//!
//! `file://` and `memory://` have no provider and get no meter (local disk is a
//! volume cost inside compute). The GCS leaf `FileSystem` backend
//! (`src/storage/persistence/filesystem/gcs_store.rs`) uses the
//! `google_cloud_storage` SDK and a raw `reqwest::Client`, so this factory does
//! not reach it; ADR-100 PR-6 moves it.

use std::sync::Arc;

use object_store::ObjectStore;
use object_store::ObjectStoreScheme;
use object_store::aws::{AmazonS3Builder, AmazonS3ConfigKey};
use object_store::azure::{AzureConfigKey, MicrosoftAzureBuilder};
use object_store::client::{HttpConnector, ReqwestConnector};
use object_store::gcp::{GoogleCloudStorageBuilder, GoogleConfigKey};
use object_store::path::Path;
use proximadb_kernel::error::StorageError;
use url::Url;

use crate::meter_owner_store::MeterOwnerStore;
use crate::provider_meter::{
    Authority, MeterSinkSource, MeteredProvider, MeteringHttpConnector, ProviderMeterSink,
    strict_unscoped_from_env,
};

/// Options for [`provider_store`] and the leaf builders.
#[derive(Debug, Default)]
pub struct ProviderStoreOptions {
    config: Vec<(String, String)>,
    connector: Option<Arc<dyn HttpConnector>>,
    sink: Option<Arc<dyn ProviderMeterSink>>,
    strict: Option<bool>,
}

impl ProviderStoreOptions {
    /// No configuration keys: the builders' own defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Forward the process environment, lower-cased so the upper-case `AWS_*`,
    /// `AZURE_*`, `GOOGLE_*` names match `object_store`'s config keys; keys a
    /// builder does not recognise are ignored (the `store_for_url` contract).
    pub fn from_env() -> Self {
        Self {
            config: std::env::vars()
                .map(|(k, v)| (k.to_ascii_lowercase(), v))
                .collect(),
            ..Self::default()
        }
    }

    /// Add one `object_store` config key (e.g. `aws_endpoint`).
    pub fn with_config(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.config
            .push((key.into().to_ascii_lowercase(), value.into()));
        self
    }

    /// Record into `sink` instead of the process-wide installed sink.
    pub fn with_sink(mut self, sink: Arc<dyn ProviderMeterSink>) -> Self {
        self.sink = Some(sink);
        self
    }

    /// Override the strict-unscoped mode (default: [`strict_unscoped_from_env`]).
    pub fn with_strict(mut self, strict: bool) -> Self {
        self.strict = Some(strict);
        self
    }

    /// Send through `connector` instead of the default reqwest connector. Test
    /// support (the fake provider); production stores always use reqwest on
    /// the caller's task, which the task-local owner scope relies on (D3).
    #[cfg(any(test, feature = "fake-provider"))]
    pub fn with_connector(mut self, connector: Arc<dyn HttpConnector>) -> Self {
        self.connector = Some(connector);
        self
    }

    fn meter(
        &self,
        provider: MeteredProvider,
        storage: Authority,
    ) -> (MeteringHttpConnector, MeterSinkSource) {
        let inner: Arc<dyn HttpConnector> = self
            .connector
            .clone()
            .unwrap_or_else(|| Arc::new(ReqwestConnector::default()));
        let sink = match &self.sink {
            Some(sink) => MeterSinkSource::Explicit(sink.clone()),
            None => MeterSinkSource::Installed,
        };
        let strict = self.strict.unwrap_or_else(strict_unscoped_from_env);
        (
            MeteringHttpConnector::new(inner, provider, storage, sink.clone(), strict),
            sink,
        )
    }
}

fn build_err(what: &str, e: impl std::fmt::Display) -> StorageError {
    StorageError::DiskIO(std::io::Error::other(format!("provider_store {what}: {e}")))
}

fn authority_of(what: &str, url: &str) -> Result<Authority, StorageError> {
    Authority::from_url_str(url).ok_or_else(|| {
        build_err(
            what,
            format!("endpoint `{url}` has no scheme://host[:port]"),
        )
    })
}

fn wrap(store: Arc<dyn ObjectStore>, sink: MeterSinkSource) -> Arc<dyn ObjectStore> {
    Arc::new(MeterOwnerStore::new(store, sink))
}

fn is_http_url(url: Option<&Url>) -> Option<&Url> {
    url.filter(|u| matches!(u.scheme(), "http" | "https"))
}

/// The authority `object_store`'s S3 client sends data requests to
/// (mirrors `AmazonS3Builder::build`, object_store 0.14.2 `aws/builder.rs:1286-1299`).
fn s3_storage_authority(b: &AmazonS3Builder, url: Option<&Url>) -> Result<Authority, StorageError> {
    let cfg = |k: AmazonS3ConfigKey| b.get_config_value(&k).filter(|v| !v.is_empty());
    if let Some(ep) =
        cfg(AmazonS3ConfigKey::S3Endpoint).or_else(|| cfg(AmazonS3ConfigKey::Endpoint))
    {
        return authority_of("s3", &ep);
    }
    if let Some(u) = is_http_url(url) {
        return Authority::from_url(u)
            .ok_or_else(|| build_err("s3", format!("url `{u}` has no host")));
    }
    if cfg(AmazonS3ConfigKey::S3Express).is_some_and(|v| v.eq_ignore_ascii_case("true")) {
        return Err(build_err(
            "s3",
            "S3 Express zonal endpoints are not supported by the metered factory",
        ));
    }
    let bucket = cfg(AmazonS3ConfigKey::Bucket)
        .or_else(|| url.and_then(|u| u.host_str().map(str::to_string)))
        .ok_or_else(|| build_err("s3", "no bucket name"))?;
    let region = cfg(AmazonS3ConfigKey::Region).unwrap_or_else(|| "us-east-1".to_string());
    let virtual_hosted = cfg(AmazonS3ConfigKey::VirtualHostedStyleRequest)
        .is_some_and(|v| v.eq_ignore_ascii_case("true"));
    let endpoint = if virtual_hosted {
        format!("https://{bucket}.s3.{region}.amazonaws.com")
    } else {
        format!("https://s3.{region}.amazonaws.com")
    };
    authority_of("s3", &endpoint)
}

/// The authority `object_store`'s Azure client sends data requests to
/// (mirrors `MicrosoftAzureBuilder::build`, object_store 0.14.2 `azure/builder.rs:1242-1277`).
fn azure_storage_authority(
    b: &MicrosoftAzureBuilder,
    url: Option<&Url>,
) -> Result<Authority, StorageError> {
    let cfg = |k: AzureConfigKey| b.get_config_value(&k).filter(|v| !v.is_empty());
    if cfg(AzureConfigKey::UseEmulator).is_some_and(|v| v.eq_ignore_ascii_case("true")) {
        let emulator = std::env::var("AZURITE_BLOB_STORAGE_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:10000".to_string());
        return authority_of("azure", &emulator);
    }
    if let Some(ep) = cfg(AzureConfigKey::Endpoint) {
        return authority_of("azure", &ep);
    }
    // `az://container@account.blob.core.windows.net`, `abfss://…@account.dfs…`
    // and `https://account.{blob,dfs}.core.windows.net` all name the account in
    // the host; the URL wins over configuration, as in `build`.
    let host = url.and_then(|u| u.host_str()).unwrap_or("");
    let fabric = host.ends_with(".fabric.microsoft.com")
        || cfg(AzureConfigKey::UseFabricEndpoint).is_some_and(|v| v.eq_ignore_ascii_case("true"));
    let account_from_host = (host.ends_with(".core.windows.net")
        || host.ends_with(".fabric.microsoft.com"))
    .then(|| host.split('.').next().unwrap_or("").to_string())
    .filter(|a| !a.is_empty());
    let account = account_from_host
        .or_else(|| cfg(AzureConfigKey::AccountName))
        .ok_or_else(|| build_err("azure", "no storage account name"))?;
    let endpoint = if fabric {
        format!("https://{account}.blob.fabric.microsoft.com")
    } else {
        format!("https://{account}.blob.core.windows.net")
    };
    authority_of("azure", &endpoint)
}

/// The authority `object_store`'s GCS client sends data requests to
/// (object_store 0.14.2 `gcp/builder.rs:589-596`). A `gcs_base_url` carried
/// inside a service-account key file is not visible here; such a store's data
/// requests would classify as `credential` (an operator-line over-count, never
/// a tenant over-charge). ADR-100 PR-6 owns GCS.
fn gcs_storage_authority(b: &GoogleCloudStorageBuilder) -> Result<Authority, StorageError> {
    let base = b
        .get_config_value(&GoogleConfigKey::BaseUrl)
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "https://storage.googleapis.com".to_string());
    authority_of("gcs", &base)
}

fn finish_s3(
    builder: AmazonS3Builder,
    url: Option<&Url>,
    opts: &ProviderStoreOptions,
) -> Result<Arc<dyn ObjectStore>, StorageError> {
    let storage = s3_storage_authority(&builder, url)?;
    let (connector, sink) = opts.meter(MeteredProvider::S3, storage);
    let store = builder
        .with_http_connector(connector)
        .build()
        .map_err(|e| build_err("S3 store build", e))?;
    Ok(wrap(Arc::new(store), sink))
}

fn finish_azure(
    builder: MicrosoftAzureBuilder,
    url: Option<&Url>,
    opts: &ProviderStoreOptions,
) -> Result<Arc<dyn ObjectStore>, StorageError> {
    let storage = azure_storage_authority(&builder, url)?;
    let (connector, sink) = opts.meter(MeteredProvider::Azure, storage);
    let store = builder
        .with_http_connector(connector)
        .build()
        .map_err(|e| build_err("Azure store build", e))?;
    Ok(wrap(Arc::new(store), sink))
}

fn finish_gcs(
    builder: GoogleCloudStorageBuilder,
    opts: &ProviderStoreOptions,
) -> Result<Arc<dyn ObjectStore>, StorageError> {
    let storage = gcs_storage_authority(&builder)?;
    let (connector, sink) = opts.meter(MeteredProvider::Gcs, storage);
    let store = builder
        .with_http_connector(connector)
        .build()
        .map_err(|e| build_err("GCS store build", e))?;
    Ok(wrap(Arc::new(store), sink))
}

/// Build the store for `url` (the `store_for_url` dispatch): cloud schemes get
/// the meter; `file://`, `memory://` and plain HTTP stores are built as
/// `object_store::parse_url_opts` builds them.
pub fn provider_store(
    url: &str,
    opts: ProviderStoreOptions,
) -> Result<(Arc<dyn ObjectStore>, Path), StorageError> {
    let parsed = Url::parse(url).map_err(|e| build_err(&format!("url `{url}`"), e))?;
    let (scheme, path) =
        ObjectStoreScheme::parse(&parsed).map_err(|e| build_err(&format!("url `{url}`"), e))?;
    let path = Path::parse(path).map_err(|e| build_err(&format!("path of `{url}`"), e))?;
    let store = match scheme {
        ObjectStoreScheme::AmazonS3 => {
            let builder = opts.config.iter().fold(
                AmazonS3Builder::new().with_url(parsed.as_str()),
                |b, (k, v)| match k.parse::<AmazonS3ConfigKey>() {
                    Ok(key) => b.with_config(key, v.clone()),
                    Err(_) => b,
                },
            );
            finish_s3(builder, Some(&parsed), &opts)?
        }
        ObjectStoreScheme::MicrosoftAzure => {
            let builder = opts.config.iter().fold(
                MicrosoftAzureBuilder::new().with_url(parsed.as_str()),
                |b, (k, v)| match k.parse::<AzureConfigKey>() {
                    Ok(key) => b.with_config(key, v.clone()),
                    Err(_) => b,
                },
            );
            finish_azure(builder, Some(&parsed), &opts)?
        }
        ObjectStoreScheme::GoogleCloudStorage => {
            let builder = opts.config.iter().fold(
                GoogleCloudStorageBuilder::new().with_url(parsed.as_str()),
                |b, (k, v)| match k.parse::<GoogleConfigKey>() {
                    Ok(key) => b.with_config(key, v.clone()),
                    Err(_) => b,
                },
            );
            finish_gcs(builder, &opts)?
        }
        _ => {
            let (store, path) = object_store::parse_url_opts(&parsed, opts.config.clone())
                .map_err(|e| build_err(&format!("parse_url({url})"), e))?;
            return Ok((Arc::from(store), path));
        }
    };
    Ok((store, path))
}

/// The S3 leaf builder: starts from `AmazonS3Builder::from_env()` (secret-less
/// credential chains: IRSA/web identity, IMDS, env keys), applies `configure`,
/// then installs the meter.
pub fn s3_store_from_env(
    configure: impl FnOnce(AmazonS3Builder) -> AmazonS3Builder,
    opts: ProviderStoreOptions,
) -> Result<Arc<dyn ObjectStore>, StorageError> {
    finish_s3(configure(AmazonS3Builder::from_env()), None, &opts)
}

/// The Azure leaf builder: starts from `MicrosoftAzureBuilder::new()`, applies
/// `configure`, then installs the meter.
pub fn azure_store(
    configure: impl FnOnce(MicrosoftAzureBuilder) -> MicrosoftAzureBuilder,
    opts: ProviderStoreOptions,
) -> Result<Arc<dyn ObjectStore>, StorageError> {
    finish_azure(configure(MicrosoftAzureBuilder::new()), None, &opts)
}

/// The GCS builder: starts from `GoogleCloudStorageBuilder::new()`, applies
/// `configure`, then installs the meter.
pub fn gcs_store(
    configure: impl FnOnce(GoogleCloudStorageBuilder) -> GoogleCloudStorageBuilder,
    opts: ProviderStoreOptions,
) -> Result<Arc<dyn ObjectStore>, StorageError> {
    finish_gcs(configure(GoogleCloudStorageBuilder::new()), &opts)
}
