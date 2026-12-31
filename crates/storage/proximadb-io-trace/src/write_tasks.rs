// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! A store's write runs to its end whether or not its caller still waits.
//!
//! A write to the log is two steps: the entry goes into the log, and the store changes its
//! memory, in the order of the log. A request future can be dropped between the two (a client
//! that disconnected, a request that timed out), and then the log holds what the store does
//! not. So a store runs both steps in a task of this module: a caller that goes away loses its
//! answer, and nothing else.
//!
//! **What bounds it:** a store has one [`WriteTasks`], and at most [`WRITES_AT_ONCE`] of its
//! writes run at a time. A caller beyond that waits in its own future, holding nothing: if it
//! goes away there, nothing of its write was begun. A write that runs inside another write
//! runs where it is, so it takes no second permit.

use std::future::Future;
use std::sync::Arc;

use tokio::sync::Semaphore;
use tokio::task::JoinHandle;

use crate::io_trace;

/// The writes of one store that run at a time.
pub const WRITES_AT_ONCE: usize = 1024;

tokio::task_local! {
    static IN_A_WRITE: ();
}

/// The write tasks of one store. Its clones are the same store's.
#[derive(Clone, Debug)]
pub struct WriteTasks {
    permits: Arc<Semaphore>,
}

/// The task of a write ended without an answer: the runtime is shutting down. Whether the
/// write reached the log is not known.
#[derive(Debug, Clone, Copy)]
pub struct WriteLost;

impl std::fmt::Display for WriteLost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the write ended without an answer: whether it reached the log is not known")
    }
}

impl std::error::Error for WriteLost {}

impl Default for WriteTasks {
    fn default() -> Self {
        Self {
            permits: Arc::new(Semaphore::new(WRITES_AT_ONCE)),
        }
    }
}

impl WriteTasks {
    /// Run `write` in a task of its own and wait for its answer. Dropping this future leaves
    /// the task running.
    pub async fn run_to_end<F>(&self, write: F) -> Result<F::Output, WriteLost>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        if IN_A_WRITE.try_with(|()| ()).is_ok() {
            return Ok(write.await);
        }
        let permit = Arc::clone(&self.permits)
            .acquire_owned()
            .await
            .map_err(|_| WriteLost)?;
        let task = spawn_carrying_trace(async move {
            let _permit = permit;
            IN_A_WRITE.scope((), write).await
        });
        match task.await {
            Ok(answer) => Ok(answer),
            Err(ended) if ended.is_panic() => std::panic::resume_unwind(ended.into_panic()),
            Err(_) => Err(WriteLost),
        }
    }
}

/// `tokio::spawn`, with the caller's I/O trace: what the task reads and writes is counted
/// where the caller's own I/O is (`task_local` values do not cross a spawn).
fn spawn_carrying_trace<F>(future: F) -> JoinHandle<F::Output>
where
    F: Future + Send + 'static,
    F::Output: Send + 'static,
{
    match io_trace::current_handle() {
        Some(trace) => tokio::spawn(io_trace::scope_with_handle(trace, future)),
        None => tokio::spawn(future),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_full_store_waits_and_begins_nothing() {
        let tasks = WriteTasks {
            permits: Arc::new(Semaphore::new(1)),
        };
        let (let_go, held) = tokio::sync::oneshot::channel::<()>();
        let (started, has_started) = tokio::sync::oneshot::channel::<()>();
        let first = tokio::spawn({
            let tasks = tasks.clone();
            async move {
                tasks
                    .run_to_end(async move {
                        let _ = started.send(());
                        held.await.map(|()| 1)
                    })
                    .await
            }
        });
        has_started.await.expect("the first write began");
        let begun = Arc::new(AtomicBool::new(false));
        let write = |begun: Arc<AtomicBool>| {
            let tasks = tasks.clone();
            tokio::spawn(async move {
                tasks
                    .run_to_end(async move { begun.store(true, Ordering::SeqCst) })
                    .await
            })
        };
        // One caller gives up while it waits; its write never begins.
        let of_the_gone = Arc::new(AtomicBool::new(false));
        let gone = write(Arc::clone(&of_the_gone));
        let waiting = write(Arc::clone(&begun));
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            !begun.load(Ordering::SeqCst) && !of_the_gone.load(Ordering::SeqCst),
            "a write began while the store was full"
        );
        gone.abort();
        assert!(gone.await.is_err(), "the caller was not stopped");

        let_go.send(()).expect("the first write is there");
        assert!(
            matches!(first.await, Ok(Ok(Ok(1)))),
            "the first write was lost"
        );
        assert!(
            matches!(waiting.await, Ok(Ok(()))),
            "the waiting write was lost"
        );
        assert!(begun.load(Ordering::SeqCst));
        assert!(!of_the_gone.load(Ordering::SeqCst));
    }
}
