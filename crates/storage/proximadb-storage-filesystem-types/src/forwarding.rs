//! `FileSystem` decorators forward most methods unchanged to the filesystem
//! they wrap; [`forward_filesystem_impl!`](crate::forward_filesystem_impl)
//! writes those forwards once.
//!
//! Each decorator (`CountingFileSystem`, `FaultInjectingFileSystem`, the
//! latency test wrapper, …) used to re-type the same twenty pass-through
//! methods, and every new decorator copied them again. The macro emits the
//! whole `#[async_trait] impl FileSystem` — the listed forwards plus the
//! methods the decorator actually changes — in a single expansion, so
//! `async_trait` only ever sees concrete `fn` items (an inner macro call left
//! inside the impl would reach `async_trait` unexpanded).

/// Implement `FileSystem` for a decorator.
///
/// ```ignore
/// forward_filesystem_impl! {
///     impl FileSystem for MyWrapper => inner;
///     forward [as_any, filesystem_type, write, delete, sync];
///     {
///         async fn read(&self, path: &str) -> FsResult<Vec<u8>> {
///             /* the behavior the wrapper adds */
///         }
///     }
/// }
/// ```
///
/// `inner` names the wrapped field (anything that derefs to a `FileSystem`).
/// Each method in `forward [..]` becomes `self.inner.<method>(..)` with the
/// trait's exact signature; the block holds every other method the decorator
/// implements. A method neither forwarded nor written keeps the trait default —
/// so always forward (or write) `sync_file` and `sync_data`: their defaults are
/// a no-op and a call to that no-op, which would silently drop the wrapped
/// filesystem's fsync.
#[macro_export]
macro_rules! forward_filesystem_impl {
    (
        impl FileSystem for $ty:ty => $inner:ident;
        forward [$($method:ident),* $(,)?];
        { $($custom:tt)* }
    ) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($custom)*], [$($method),*]);
    };

    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], []) => {
        #[$crate::__async_trait::async_trait]
        impl $crate::FileSystem for $ty {
            $($acc)*
        }
    };

    // ---- synchronous methods --------------------------------------------
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [as_any $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            fn as_any(&self) -> &dyn std::any::Any {
                self.$inner.as_any()
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [filesystem_type $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            fn filesystem_type(&self) -> &'static str {
                self.$inner.filesystem_type()
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [supports_mmap $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            fn supports_mmap(&self) -> bool {
                self.$inner.supports_mmap()
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [range_coalesce_policy $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            fn range_coalesce_policy(&self) -> Option<$crate::RangeCoalescePolicy> {
                self.$inner.range_coalesce_policy()
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [supports_bounded_local_file_write $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            fn supports_bounded_local_file_write(&self) -> bool {
                self.$inner.supports_bounded_local_file_write()
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [supports_append $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            fn supports_append(&self) -> bool {
                self.$inner.supports_append()
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [supports_conditional_replace $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            fn supports_conditional_replace(&self) -> bool {
                self.$inner.supports_conditional_replace()
            }
        ], [$($rest),*]);
    };

    // ---- reads --------------------------------------------------------------
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [read $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn read(&self, path: &str) -> $crate::FsResult<Vec<u8>> {
                self.$inner.read(path).await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [read_range $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn read_range(
                &self,
                path: &str,
                offset: u64,
                length: u64,
            ) -> $crate::FsResult<Vec<u8>> {
                self.$inner.read_range(path, offset, length).await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [read_ranges $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn read_ranges(
                &self,
                path: &str,
                ranges: Vec<std::ops::Range<u64>>,
            ) -> $crate::FsResult<Vec<Vec<u8>>> {
                self.$inner.read_ranges(path, ranges).await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [get_mmap $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn get_mmap(&self, path: &str) -> $crate::FsResult<Option<$crate::__memmap2::Mmap>> {
                self.$inner.get_mmap(path).await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [exists $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn exists(&self, path: &str) -> $crate::FsResult<bool> {
                self.$inner.exists(path).await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [metadata $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn metadata(&self, path: &str) -> $crate::FsResult<$crate::FsFileMetadata> {
                self.$inner.metadata(path).await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [list $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn list(&self, path: &str) -> $crate::FsResult<Vec<$crate::DirEntry>> {
                self.$inner.list(path).await
            }
        ], [$($rest),*]);
    };

    // ---- writes, handles and namespace operations -------------------------
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [write $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn write(
                &self,
                path: &str,
                data: &[u8],
                options: Option<$crate::FileOptions>,
            ) -> $crate::FsResult<()> {
                self.$inner.write(path, data, options).await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [publish_immutable_file $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn publish_immutable_file(&self, path: &str, data: &[u8]) -> $crate::FsResult<()> {
                self.$inner.publish_immutable_file(path, data).await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [write_local_file $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn write_local_file(
                &self,
                path: &str,
                local_path: &std::path::Path,
                options: Option<$crate::FileOptions>,
            ) -> $crate::FsResult<u64> {
                self.$inner.write_local_file(path, local_path, options).await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [write_if_absent $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn write_if_absent(
                &self,
                path: &str,
                data: &[u8],
                options: Option<$crate::FileOptions>,
            ) -> $crate::FsResult<()> {
                self.$inner.write_if_absent(path, data, options).await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [append $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn append(&self, path: &str, data: &[u8]) -> $crate::FsResult<()> {
                self.$inner.append(path, data).await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [compare_exchange $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn compare_exchange(
                &self,
                path: &str,
                expected: Option<&[u8]>,
                replacement: &[u8],
                guards: &[(&str, Option<&[u8]>)],
            ) -> $crate::FsResult<bool> {
                self.$inner
                    .compare_exchange(path, expected, replacement, guards)
                    .await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [delete $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn delete(&self, path: &str) -> $crate::FsResult<()> {
                self.$inner.delete(path).await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [create_dir $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn create_dir(&self, path: &str) -> $crate::FsResult<()> {
                self.$inner.create_dir(path).await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [create_dir_all $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn create_dir_all(&self, path: &str) -> $crate::FsResult<()> {
                self.$inner.create_dir_all(path).await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [remove_dir_all $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn remove_dir_all(&self, path: &str) -> $crate::FsResult<()> {
                self.$inner.remove_dir_all(path).await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [copy $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn copy(&self, from: &str, to: &str) -> $crate::FsResult<()> {
                self.$inner.copy(from, to).await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [copy_with_options $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn copy_with_options(
                &self,
                from: &str,
                to: &str,
                options: Option<$crate::FileOptions>,
            ) -> $crate::FsResult<()> {
                self.$inner.copy_with_options(from, to, options).await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [move_file $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn move_file(&self, from: &str, to: &str) -> $crate::FsResult<()> {
                self.$inner.move_file(from, to).await
            }
        ], [$($rest),*]);
    };
    // Durability barriers. A decorator must forward both: the trait defaults
    // are `sync_file` = `Ok(())` and `sync_data` = `self.sync_file`, so one
    // that forwards neither turns every fsync on the wrapped filesystem into a
    // silent no-op (TD-FSDECOR-1).
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [sync_file $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn sync_file(&self, path: &str) -> $crate::FsResult<()> {
                self.$inner.sync_file(path).await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [sync_data $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn sync_data(&self, path: &str) -> $crate::FsResult<()> {
                self.$inner.sync_data(path).await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [sync $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn sync(&self) -> $crate::FsResult<()> {
                self.$inner.sync().await
            }
        ], [$($rest),*]);
    };
    (@munch $ty:ty, $inner:ident, [$($acc:tt)*], [open_file $(, $rest:ident)*]) => {
        $crate::forward_filesystem_impl!(@munch $ty, $inner, [$($acc)*
            async fn open_file(
                &self,
                path: &str,
                create: bool,
            ) -> $crate::FsResult<Box<dyn $crate::FilesystemFile>> {
                self.$inner.open_file(path, create).await
            }
        ], [$($rest),*]);
    };
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::FileSystem;
    use crate::counting::{CountingFileSystem, GetCounters};
    use crate::faults::FaultInjectingFileSystem;
    use crate::testing::SyncRecorder;

    /// TD-FSDECOR-1: a decorator must pass both durability barriers through.
    /// The trait defaults are `sync_file` = `Ok(())` and `sync_data` =
    /// `self.sync_file`, so a decorator that forwards neither turns every
    /// fsync on the wrapped (local) filesystem into a silent no-op.
    async fn assert_barriers_reach_inner(decorated: &dyn FileSystem, inner: &SyncRecorder) {
        decorated.sync_file("seg.pax").await.expect("sync_file");
        decorated.sync_data("wal.log").await.expect("sync_data");
        assert_eq!(
            inner.synced(),
            vec!["file seg.pax".to_string(), "data wal.log".to_string()],
            "the decorator must forward sync_file and sync_data to the wrapped filesystem"
        );
    }

    #[test]
    fn counting_file_system_forwards_durability_barriers() {
        let inner = Arc::new(SyncRecorder::default());
        let decorated = CountingFileSystem::new(inner.clone(), Arc::new(GetCounters::default()));
        futures::executor::block_on(assert_barriers_reach_inner(&decorated, &inner));
    }

    #[test]
    fn fault_injecting_file_system_forwards_durability_barriers() {
        let inner = Arc::new(SyncRecorder::default());
        let decorated = FaultInjectingFileSystem::new(inner.clone());
        futures::executor::block_on(assert_barriers_reach_inner(&decorated, &inner));
    }
}
