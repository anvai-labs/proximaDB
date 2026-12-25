// Tests of `KeyRing` over the real local backend. They live in the root crate
// for the reason `encryption_filesystem_tests.rs` gives.

use std::sync::Arc;

use tempfile::TempDir;

use crate::storage::encryption::key_ring::{KeyRing, KeyScope, LocalKeyWrapper};
use crate::storage::persistence::filesystem::FileSystem;
use crate::storage::persistence::filesystem::local::{LocalConfig, LocalFileSystem};

struct Fixture {
    dir: TempDir,
    store: Arc<dyn FileSystem>,
}

impl Fixture {
    async fn new() -> Self {
        let dir = TempDir::new().unwrap();
        let config = LocalConfig {
            root_dir: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let store = Arc::new(LocalFileSystem::new(config).await.unwrap());
        Self { dir, store }
    }

    /// A server process: its own memory over the shared store.
    fn ring(&self, root: u8) -> KeyRing {
        KeyRing::new(self.store.clone(), Arc::new(LocalKeyWrapper([root; 32])))
    }

    fn scope(&self, tenant: &str, collection: Option<&str>) -> KeyScope {
        let base = self.dir.path().display();
        KeyScope {
            tenant_dir: format!("{base}/{tenant}/_keys/tenant"),
            collection_dir: collection.map(|c| format!("{base}/{tenant}/_keys/{c}")),
        }
    }
}

#[tokio::test]
async fn every_scope_has_its_own_key_and_a_restart_finds_it() {
    let f = Fixture::new().await;
    let ring = f.ring(1);
    let scopes = [
        f.scope("t1", None),
        f.scope("t1", Some("c1")),
        f.scope("t1", Some("c2")),
        f.scope("t2", Some("c1")),
    ];
    let mut keys = Vec::new();
    for scope in &scopes {
        keys.push(ring.current(scope).await.unwrap());
    }
    for (i, a) in keys.iter().enumerate() {
        for b in &keys[i + 1..] {
            assert_ne!(a.key, b.key);
        }
    }
    let restarted = f.ring(1);
    for (scope, key) in scopes.iter().zip(&keys) {
        assert_eq!(&restarted.current(scope).await.unwrap(), key);
    }
}

#[tokio::test]
async fn a_rotation_changes_the_key_of_new_files_and_keeps_the_old_one() {
    let f = Fixture::new().await;
    let ring = f.ring(1);
    let collection = f.scope("t1", Some("c1"));
    let old = ring.current(&collection).await.unwrap();
    let new = ring.rotate(&collection).await.unwrap();
    assert_ne!(old.key, new.key);
    // A tenant rotation must leave keys wrapped by the old tenant key readable.
    ring.rotate(&f.scope("t1", None)).await.unwrap();

    for ring in [ring, f.ring(1)] {
        assert_eq!(ring.current(&collection).await.unwrap(), new);
        assert_eq!(ring.by_id(&collection, old.id).await.unwrap(), old.key);
    }
}

/// Two servers whose first writes race each leave a key. Both stay readable.
#[tokio::test]
async fn keys_created_by_two_servers_are_both_readable() {
    let f = Fixture::new().await;
    let (a, b) = (f.ring(1), f.ring(1));
    let scope = f.scope("t1", Some("c1"));
    let (from_a, from_b) = tokio::join!(a.rotate(&scope), b.rotate(&scope));
    let (from_a, from_b) = (from_a.unwrap(), from_b.unwrap());
    assert_ne!(from_a.id, from_b.id);
    for ring in [a, b, f.ring(1)] {
        for key in [&from_a, &from_b] {
            assert_eq!(ring.by_id(&scope, key.id).await.unwrap(), key.key);
        }
    }
}

#[tokio::test]
async fn a_destroyed_key_is_gone_and_other_collections_keep_theirs() {
    let f = Fixture::new().await;
    let ring = f.ring(1);
    let (dropped, kept) = (f.scope("t1", Some("c1")), f.scope("t1", Some("c2")));
    let old = ring.current(&dropped).await.unwrap();
    let other = ring.current(&kept).await.unwrap();
    ring.rotate(&dropped).await.unwrap();

    let dir = dropped.collection_dir.as_deref().unwrap();
    assert_eq!(ring.destroy(dir).await.unwrap(), 2);

    for ring in [ring, f.ring(1)] {
        assert!(ring.by_id(&dropped, old.id).await.is_err());
        assert_eq!(ring.by_id(&kept, other.id).await.unwrap(), other.key);
    }
}

#[tokio::test]
async fn a_wrong_root_key_is_an_error_and_not_a_new_key() {
    let f = Fixture::new().await;
    let scope = f.scope("t1", Some("c1"));
    f.ring(1).current(&scope).await.unwrap();
    assert!(f.ring(2).current(&scope).await.is_err());
}

/// Someone who can write to the store must not be able to give one collection
/// the key of another.
#[tokio::test]
async fn a_key_object_moved_to_another_collection_does_not_open() {
    let f = Fixture::new().await;
    let ring = f.ring(1);
    let (from, to) = (f.scope("t1", Some("c1")), f.scope("t1", Some("c2")));
    let key = ring.current(&from).await.unwrap();
    let (from, to_dir) = (
        from.collection_dir.unwrap(),
        to.collection_dir.as_ref().unwrap(),
    );
    let entries = f.store.list(&from).await.unwrap();
    assert_eq!(entries.len(), 1);
    f.store.create_dir_all(to_dir).await.unwrap();
    let name = &entries[0].name;
    f.store
        .copy(&format!("{from}/{name}"), &format!("{to_dir}/{name}"))
        .await
        .unwrap();
    let error = ring.by_id(&to, key.id).await.unwrap_err();
    assert!(
        format!("{error:#}").contains("open key object"),
        "{error:#}"
    );
}
