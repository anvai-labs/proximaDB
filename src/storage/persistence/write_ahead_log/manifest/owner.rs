// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! The id of a data directory, which names the folder of its WAL manifest (TD-WAL-8). It
//! lies beside the system catalog, because the collection ids a manifest entry speaks of
//! come from that catalog. Two directories given one manifest location so never read each
//! other's entries. The server and the embedded library read it here.

use anyhow::{Context as _, Result};

use crate::storage::persistence::filesystem::{
    FileOptions, FilesystemError, FilesystemFactory, local::LocalFileSystem,
};

/// The object that holds the id, below the catalog's location.
const OWNER_FILE: &str = "manifest-owner.id";

/// True for a key, relative to the catalog's location, that names the id.
pub fn is_owner_file_key(key: &str) -> bool {
    key == OWNER_FILE
}

/// Read the id of the directory whose catalog is at `metadata_url`, making it on the
/// first start; `true` with it when this call found none. A failed read is never taken
/// for "none yet".
pub(super) async fn owner_of(
    filesystem: &FilesystemFactory,
    metadata_url: &str,
) -> Result<(String, bool)> {
    let base = if metadata_url.contains("://") {
        metadata_url.to_string()
    } else {
        format!("file://{metadata_url}")
    };
    let url = format!("{}/{OWNER_FILE}", base.trim_end_matches('/'));
    let store = filesystem.get_filesystem(&url)?;
    match store.read(&url).await {
        Ok(held) => return Ok((parse(&url, &held)?, false)),
        Err(FilesystemError::NotFound(_)) => {}
        Err(error) => return Err(error).with_context(|| format!("cannot read {url}")),
    }
    let id = uuid::Uuid::new_v4().to_string();
    let line = format!("{id}\n");
    // A half-written id would stop every later start, so it appears whole or not at all:
    // by a link on a local disk, while an object store's create is whole by itself.
    let made = match store.as_any().downcast_ref::<LocalFileSystem>() {
        Some(local) => local.create_whole(&url, line.as_bytes()).await,
        None => {
            let options = FileOptions {
                create_dirs: true,
                ..Default::default()
            };
            store
                .write_if_absent(&url, line.as_bytes(), Some(options))
                .await
        }
    };
    match made {
        Ok(()) | Err(FilesystemError::AlreadyExists(_)) => {}
        Err(error) => return Err(error).with_context(|| format!("cannot write {url}")),
    }
    // Read back: another start may have made it first.
    let held = store
        .read(&url)
        .await
        .with_context(|| format!("cannot read {url}"))?;
    Ok((parse(&url, &held)?, true))
}

fn parse(url: &str, held: &[u8]) -> Result<String> {
    let id = std::str::from_utf8(held).unwrap_or_default().trim();
    anyhow::ensure!(
        uuid::Uuid::parse_str(id).is_ok(),
        "{url} does not hold an id. The id is the name of this directory's folder at the WAL \
         manifest's location; write it back from there"
    );
    Ok(id.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn factory() -> Result<FilesystemFactory> {
        Ok(FilesystemFactory::create(Default::default()).await?)
    }

    fn url(dir: &tempfile::TempDir) -> String {
        format!("file://{}/metadata", dir.path().display())
    }

    #[tokio::test]
    async fn a_directory_keeps_its_id_and_another_gets_its_own() -> Result<()> {
        let filesystem = factory().await?;
        let (one, two) = (tempfile::tempdir()?, tempfile::tempdir()?);

        let (first, _) = owner_of(&filesystem, &url(&one)).await?;

        assert_eq!(
            owner_of(&filesystem, &url(&one)).await?,
            (first.clone(), false)
        );
        assert_ne!(owner_of(&filesystem, &url(&two)).await?.0, first);
        Ok(())
    }

    #[tokio::test]
    async fn first_starts_at_one_time_end_with_one_id() -> Result<()> {
        let filesystem = factory().await?;
        let dir = tempfile::tempdir()?;
        let at = url(&dir);

        let ids = futures::future::try_join_all((0..8).map(|_| owner_of(&filesystem, &at))).await?;

        assert!(ids.iter().all(|(id, _)| *id == ids[0].0), "{ids:?}");
        let left = std::fs::read_dir(dir.path().join("metadata/___temp"))?.count();
        assert_eq!(left, 0, "a staged file is left");
        Ok(())
    }

    /// The id is never written under its own name: where it cannot be staged, there is no
    /// id at all, and what a killed start left staged is not read.
    #[tokio::test]
    async fn an_id_appears_whole_or_not_at_all() -> Result<()> {
        let filesystem = factory().await?;
        let dir = tempfile::tempdir()?;
        let metadata = dir.path().join("metadata");
        std::fs::create_dir_all(&metadata)?;
        std::fs::write(metadata.join("___temp"), "in the way")?;
        assert!(owner_of(&filesystem, &url(&dir)).await.is_err());
        assert!(!metadata.join(OWNER_FILE).exists());

        std::fs::remove_file(metadata.join("___temp"))?;
        std::fs::create_dir_all(metadata.join("___temp"))?;
        std::fs::write(metadata.join("___temp/left.tmp"), "")?;
        owner_of(&filesystem, &url(&dir)).await?;
        Ok(())
    }

    #[tokio::test]
    async fn a_damaged_id_stops_and_is_not_replaced() -> Result<()> {
        let filesystem = factory().await?;
        let dir = tempfile::tempdir()?;
        std::fs::create_dir_all(dir.path().join("metadata"))?;
        let file = dir.path().join("metadata").join(OWNER_FILE);
        std::fs::write(&file, "")?;

        let error = owner_of(&filesystem, &url(&dir)).await.unwrap_err();

        assert!(error.to_string().contains(OWNER_FILE), "{error:#}");
        assert_eq!(std::fs::read(&file)?, b"");
        Ok(())
    }
}
