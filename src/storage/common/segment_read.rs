//! Reading a directory of flushed segments that a compaction may rewrite.

use crate::storage::persistence::filesystem::{DirEntry, FileSystem, FilesystemError};

/// The entries of a segment directory. One that does not exist is empty: nothing
/// has been flushed yet. Any other failure is an error, never "no segments".
pub(crate) async fn list_segments(fs: &dyn FileSystem, url: &str) -> anyhow::Result<Vec<DirEntry>> {
    match fs.list(url).await {
        Err(error) if error.is_not_found() => Ok(Vec::new()),
        listed => listed.map_err(|error| {
            anyhow::Error::from(error).context(format!("cannot list segment directory {url}"))
        }),
    }
}

/// One spelling per place in an object store: an alias of the scheme is folded (not
/// `s3a`, which no filesystem is registered for), and on S3 and Azure the key is spelled as the store holds it, where a run of slashes is
/// one slash. GCS keeps the key as it was given.
pub(crate) fn stored_location(url: &str) -> String {
    let canonical = proximadb_cache::canonical_location(url);
    let parts = canonical.split_once("://").and_then(|(scheme, location)| {
        let (bucket, key) = location.split_once('/')?;
        matches!(scheme, "s3" | "az").then_some((scheme, bucket, key))
    });
    match parts {
        Some((scheme, bucket, key)) => {
            let key = object_store::path::Path::from(key);
            format!("{scheme}://{bucket}/{key}")
        }
        None => canonical,
    }
}

/// Run a read that lists segments and then opens them. Compaction publishes its
/// output before it deletes its inputs, so a read that listed an input and then
/// misses it starts again from a fresh listing. A second miss reaches the caller.
pub(crate) async fn retry_missing_segment<T, Read>(read: impl Fn() -> Read) -> anyhow::Result<T>
where
    Read: std::future::Future<Output = anyhow::Result<T>>,
{
    match read().await {
        Err(error)
            if error
                .downcast_ref::<FilesystemError>()
                .is_some_and(FilesystemError::is_not_found) =>
        {
            tracing::debug!(%error, "a listed segment is gone; listing again");
            read().await
        }
        result => result,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::persistence::filesystem::local::{LocalConfig, LocalFileSystem};
    use anyhow::Context;
    use std::sync::Mutex;

    /// A missing segment is listed again, once; any other failure reaches the
    /// caller at once.
    #[tokio::test]
    async fn a_missing_segment_is_listed_again_once() {
        let missing = || FilesystemError::NotFound("a.pax".to_string());
        let denied = FilesystemError::PermissionDenied("a.pax".to_string());
        for (failures, reads, ok) in [
            (vec![missing()], 2, true),
            (vec![missing(), missing()], 2, false),
            (vec![denied], 1, false),
        ] {
            let failures = Mutex::new((failures, 0));
            let result = retry_missing_segment(|| async {
                let mut failures = failures.lock().unwrap();
                failures.1 += 1;
                match failures.0.pop() {
                    Some(failure) => Err(failure).context("reading a segment"),
                    None => Ok(()),
                }
            })
            .await;
            assert_eq!(result.is_ok(), ok, "{result:?}");
            assert_eq!(failures.lock().unwrap().1, reads);
        }
    }

    /// Only a directory that does not exist is empty.
    #[tokio::test]
    async fn a_directory_that_cannot_be_listed_is_an_error() {
        let fs = LocalFileSystem::new(LocalConfig::default()).await.unwrap();
        let dir = tempfile::tempdir().unwrap();
        let url = |name: &str| format!("file://{}/{name}", dir.path().display());
        assert!(list_segments(&fs, &url("none")).await.unwrap().is_empty());
        std::fs::write(dir.path().join("file"), b"x").unwrap();
        assert!(list_segments(&fs, &url("file")).await.is_err());
    }
}
