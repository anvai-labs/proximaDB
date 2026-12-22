use pgdatalake_core::published_reader::workers::ReaderWorkers;
use std::{
    thread,
    time::{Duration, Instant},
};

pub const LIMIT: Duration = Duration::from_secs(5);

pub fn available(pool: &ReaderWorkers, count: usize) {
    let deadline = Instant::now() + LIMIT;
    while pool.available() != count {
        assert!(
            Instant::now() < deadline,
            "worker leak or failed registration"
        );
        thread::sleep(Duration::from_millis(1));
    }
}

pub fn host(width: usize, test: impl FnOnce(&ReaderWorkers)) {
    thread::scope(|scope| {
        let pool = ReaderWorkers::default();
        // Close even if an assertion unwinds, before scope joins its threads.
        struct Close(ReaderWorkers);
        impl Drop for Close {
            fn drop(&mut self) {
                self.0.close();
            }
        }
        let _close = Close(pool.clone());
        for _ in 0..width {
            let worker = pool.clone();
            thread::Builder::new()
                .name("scan-test-worker".into())
                .spawn_scoped(scope, move || worker.serve().unwrap())
                .unwrap();
        }
        available(&pool, width);
        test(&pool);
    });
}
