//! Data keys for encrypted files: one random key per scope (a tenant or a
//! collection), stored wrapped by the key above it.
//!
//! ```text
//! root key (KeyWrapper) ─wraps─► tenant key ─wraps─► collection key ─seals─► files
//! ```
//!
//! * Every key has a random [`KeyId`] and its own object, `{dir}/{created_ms}-{id}.key`.
//!   No key object is ever overwritten, so two servers that create a key for one
//!   scope at the same time leave two usable keys, also on a store without
//!   conditional writes. A sealed file names its key, so either can be read.
//! * Rotation adds a key. New files use the newest one and old files still open.
//! * Deleting a scope's key objects makes its files unreadable. A server that has
//!   the key in memory must be told ([`KeyRing::forget`]), and a store that keeps
//!   old object versions still has the wrapped key.
//!
//! A wrapped key is bound to its directory and id: moving a key object to another
//! scope makes it an error, not a key.

use std::collections::HashMap;
use std::sync::{Arc, PoisonError, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, ensure};
use async_trait::async_trait;
use proximadb_storage_filesystem_types::{FileOptions, FileSystem};
use rand::Rng;

use super::sealed_file::KeyId;
use super::{decrypt_data_with_aad, encrypt_data_with_aad, generate_key};

const KEY_SUFFIX: &str = ".key";

/// Wraps the topmost data keys. The root key never leaves the implementation,
/// which is where a customer-managed key service can plug in.
#[async_trait]
pub trait KeyWrapper: Send + Sync {
    /// Encrypt `key`, bound to `aad`.
    async fn wrap(&self, key: &[u8; 32], aad: &[u8]) -> Result<Vec<u8>>;
    /// Decrypt a key that [`wrap`](Self::wrap) returned for the same `aad`.
    async fn unwrap(&self, wrapped: &[u8], aad: &[u8]) -> Result<[u8; 32]>;
}

/// A [`KeyWrapper`] whose key is in this process's memory.
pub struct LocalKeyWrapper(pub [u8; 32]);

#[async_trait]
impl KeyWrapper for LocalKeyWrapper {
    async fn wrap(&self, key: &[u8; 32], aad: &[u8]) -> Result<Vec<u8>> {
        encrypt_data_with_aad(&self.0, key, aad)
    }

    async fn unwrap(&self, wrapped: &[u8], aad: &[u8]) -> Result<[u8; 32]> {
        decrypt_data_with_aad(&self.0, wrapped, aad)?
            .try_into()
            .map_err(|_| anyhow!("wrapped key has the wrong length"))
    }
}

/// Where the keys of one file are stored.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct KeyScope {
    /// Directory of the tenant's keys, without a trailing slash.
    pub tenant_dir: String,
    /// Directory of the collection's keys. `None` for a file that belongs to the
    /// tenant and to no collection: the tenant key seals it.
    pub collection_dir: Option<String>,
}

/// A key in memory. `Debug` shows only its id.
#[derive(Clone, PartialEq, Eq)]
pub struct DataKey {
    /// Name written in the header of the files it seals.
    pub id: KeyId,
    /// The secret.
    pub key: [u8; 32],
}

impl std::fmt::Debug for DataKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DataKey({})", hex(&self.id))
    }
}

#[derive(Default)]
struct DirKeys {
    newest: Option<DataKey>,
    by_id: HashMap<KeyId, [u8; 32]>,
}

/// Creates, finds and caches data keys.
pub struct KeyRing {
    /// The store below the encrypting wrapper: key objects are wrapped already.
    store: Arc<dyn FileSystem>,
    root: Arc<dyn KeyWrapper>,
    cache: RwLock<HashMap<String, DirKeys>>,
}

impl KeyRing {
    /// Keys stored in `store`, wrapped at the top by `root`.
    pub fn new(store: Arc<dyn FileSystem>, root: Arc<dyn KeyWrapper>) -> Self {
        Self {
            store,
            root,
            cache: RwLock::default(),
        }
    }

    /// The key that seals new files of `scope`, created on first use.
    pub async fn current(&self, scope: &KeyScope) -> Result<DataKey> {
        let tenant = self.newest_or_new(&scope.tenant_dir, &*self.root).await?;
        match &scope.collection_dir {
            None => Ok(tenant),
            Some(dir) => {
                let parent = Parent {
                    ring: self,
                    tenant_dir: &scope.tenant_dir,
                };
                self.newest_or_new(dir, &parent).await
            }
        }
    }

    /// The key a file of `scope` names. An unknown id is an error.
    pub async fn by_id(&self, scope: &KeyScope, id: KeyId) -> Result<[u8; 32]> {
        match &scope.collection_dir {
            None => self.find(&scope.tenant_dir, id, &*self.root).await,
            Some(dir) => {
                let parent = Parent {
                    ring: self,
                    tenant_dir: &scope.tenant_dir,
                };
                self.find(dir, id, &parent).await
            }
        }
    }

    /// Add a key to `scope`'s innermost level and use it for new files.
    pub async fn rotate(&self, scope: &KeyScope) -> Result<DataKey> {
        // The tenant key must exist before it can wrap anything.
        self.newest_or_new(&scope.tenant_dir, &*self.root).await?;
        match &scope.collection_dir {
            None => self.create(&scope.tenant_dir, &*self.root).await,
            Some(dir) => {
                let parent = Parent {
                    ring: self,
                    tenant_dir: &scope.tenant_dir,
                };
                self.create(dir, &parent).await
            }
        }
    }

    /// Delete every key object of a collection, then forget its keys.
    pub async fn destroy(&self, collection_dir: &str) -> Result<usize> {
        let names = self.key_objects(collection_dir).await?;
        for (_, _, path) in &names {
            self.store
                .delete(path)
                .await
                .with_context(|| format!("delete key object {path}"))?;
        }
        self.forget(collection_dir);
        Ok(names.len())
    }

    /// Drop a directory's keys from memory.
    pub fn forget(&self, dir: &str) {
        self.cache
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(dir);
    }

    async fn newest_or_new(&self, dir: &str, wrapper: &dyn KeyWrapper) -> Result<DataKey> {
        if let Some(key) = self.cached(dir, |keys| keys.newest.clone()) {
            return Ok(key);
        }
        match self.key_objects(dir).await?.pop() {
            None => self.create(dir, wrapper).await,
            Some((_, id, path)) => {
                let key = DataKey {
                    id,
                    key: self.load(dir, id, &path, wrapper).await?,
                };
                self.remember(dir, &key, true);
                Ok(key)
            }
        }
    }

    async fn find(&self, dir: &str, id: KeyId, wrapper: &dyn KeyWrapper) -> Result<[u8; 32]> {
        if let Some(key) = self.cached(dir, |keys| keys.by_id.get(&id).copied()) {
            return Ok(key);
        }
        let (_, _, path) = self
            .key_objects(dir)
            .await?
            .into_iter()
            .find(|(_, candidate, _)| *candidate == id)
            .ok_or_else(|| anyhow!("no key {} in {dir}", hex(&id)))?;
        let key = self.load(dir, id, &path, wrapper).await?;
        self.remember(dir, &DataKey { id, key }, false);
        Ok(key)
    }

    async fn create(&self, dir: &str, wrapper: &dyn KeyWrapper) -> Result<DataKey> {
        let key = DataKey {
            id: rand::thread_rng().r#gen(),
            key: generate_key(),
        };
        let wrapped = wrapper.wrap(&key.key, &aad(dir, key.id)).await?;
        // A clock that went backwards must not make an older key the newest.
        let after = self.key_objects(dir).await?.last().map_or(0, |last| last.0);
        let created = now_ms().max(after.saturating_add(1));
        let path = format!("{dir}/{created:016}-{}{KEY_SUFFIX}", hex(&key.id));
        let options = FileOptions {
            create_dirs: true,
            ..Default::default()
        };
        self.store
            .write(&path, &wrapped, Some(options))
            .await
            .with_context(|| format!("store key object {path}"))?;
        // Data sealed with a key that is not durable would be lost.
        self.store
            .sync_file(&path)
            .await
            .with_context(|| format!("sync key object {path}"))?;
        self.remember(dir, &key, true);
        Ok(key)
    }

    async fn load(
        &self,
        dir: &str,
        id: KeyId,
        path: &str,
        wrapper: &dyn KeyWrapper,
    ) -> Result<[u8; 32]> {
        let wrapped = self
            .store
            .read(path)
            .await
            .with_context(|| format!("read key object {path}"))?;
        wrapper
            .unwrap(&wrapped, &aad(dir, id))
            .await
            .with_context(|| format!("open key object {path}"))
    }

    /// `(created, id, path)` of a directory's keys, oldest first.
    async fn key_objects(&self, dir: &str) -> Result<Vec<(u64, KeyId, String)>> {
        let entries = match self.store.list(dir).await {
            Ok(entries) => entries,
            // A local directory that was never written.
            Err(e) if !self.store.exists(dir).await.unwrap_or(true) => {
                tracing::debug!(dir, error = %e, "no key directory yet");
                Vec::new()
            }
            Err(e) => return Err(anyhow!("list keys in {dir}: {e}")),
        };
        let mut keys = Vec::new();
        for entry in entries {
            let Some(name) = entry.name.strip_suffix(KEY_SUFFIX) else {
                continue;
            };
            let name = name.rsplit('/').next().unwrap_or(name);
            let (created, id) = parse_name(name)
                .with_context(|| format!("unreadable key object name {name} in {dir}"))?;
            keys.push((created, id, format!("{dir}/{name}{KEY_SUFFIX}")));
        }
        keys.sort_unstable();
        Ok(keys)
    }

    fn cached<T>(&self, dir: &str, pick: impl FnOnce(&DirKeys) -> Option<T>) -> Option<T> {
        self.cache
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(dir)
            .and_then(pick)
    }

    fn remember(&self, dir: &str, key: &DataKey, newest: bool) {
        let mut cache = self.cache.write().unwrap_or_else(PoisonError::into_inner);
        let keys = cache.entry(dir.to_string()).or_default();
        keys.by_id.insert(key.id, key.key);
        if newest {
            keys.newest = Some(key.clone());
        }
    }
}

/// Wraps collection keys with the tenant's newest key and prefixes its id.
struct Parent<'a> {
    ring: &'a KeyRing,
    tenant_dir: &'a str,
}

#[async_trait]
impl KeyWrapper for Parent<'_> {
    async fn wrap(&self, key: &[u8; 32], aad: &[u8]) -> Result<Vec<u8>> {
        let tenant = self
            .ring
            .newest_or_new(self.tenant_dir, &*self.ring.root)
            .await?;
        let mut out = tenant.id.to_vec();
        out.extend(encrypt_data_with_aad(&tenant.key, key, aad)?);
        Ok(out)
    }

    async fn unwrap(&self, wrapped: &[u8], aad: &[u8]) -> Result<[u8; 32]> {
        let (id, sealed) = wrapped
            .split_first_chunk::<16>()
            .ok_or_else(|| anyhow!("wrapped collection key is too short"))?;
        let tenant = self
            .ring
            .find(self.tenant_dir, *id, &*self.ring.root)
            .await?;
        LocalKeyWrapper(tenant).unwrap(sealed, aad).await
    }
}

fn aad(dir: &str, id: KeyId) -> Vec<u8> {
    let mut aad = b"proximadb/data-key/v1\0".to_vec();
    aad.extend_from_slice(&id);
    aad.extend_from_slice(dir.as_bytes());
    aad
}

fn parse_name(name: &str) -> Result<(u64, KeyId)> {
    let (created, id) = name.split_once('-').context("no separator")?;
    ensure!(
        id.len() == 32 && id.is_ascii(),
        "the id is not 32 hex digits"
    );
    let mut out = KeyId::default();
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&id[2 * i..2 * i + 2], 16)?;
    }
    Ok((created.parse()?, out))
}

fn hex(id: &KeyId) -> String {
    id.iter().map(|b| format!("{b:02x}")).collect()
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}
