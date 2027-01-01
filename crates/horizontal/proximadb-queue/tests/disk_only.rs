//! A topic no consumer reads is kept on disk and not in memory.

use proximadb_queue::{Message, QueueClient, QueueConfig, TopicConfig};
use std::sync::Arc;
use std::time::Duration;

const LETTERS: &str = "letters";
const LIVE: &str = "live";

async fn open(root: &std::path::Path) -> Arc<QueueClient> {
    let small = TopicConfig {
        partition_count: 1,
        memory_capacity: 8,
        ..Default::default()
    };
    let letters = TopicConfig {
        disk_only: true,
        ..small.clone()
    };
    QueueClient::open(QueueConfig {
        root: format!("file://{}", root.display()),
        topics: [(LETTERS.to_string(), letters), (LIVE.to_string(), small)].into(),
        ..QueueConfig::default()
    })
    .await
    .expect("open")
}

async fn send(queue: &Arc<QueueClient>, topic: &str, body: u32) {
    queue
        .producer()
        .send(Message::new(topic, "tenant", body.to_be_bytes().to_vec()))
        .await
        .unwrap_or_else(|error| panic!("send {body} to {topic}: {error}"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_disk_only_topic_takes_more_than_the_memory_capacity_and_a_restart_keeps_it() {
    let dir = tempfile::tempdir().expect("tempdir");
    for start in [0, 50] {
        let queue = open(dir.path()).await;
        for body in start..start + 50 {
            send(&queue, LETTERS, body).await;
        }
        // The other topic of the same queue is served.
        send(&queue, LIVE, start).await;
        let consumer = queue.consumer("group");
        consumer.subscribe(LIVE, &[0]).await.expect("subscribe");
        let delivered = consumer
            .poll(8, Duration::from_millis(200))
            .await
            .expect("poll");
        assert!(!delivered.is_empty());
        let ids: Vec<_> = delivered.iter().map(|d| d.message_id.clone()).collect();
        consumer.ack(&ids).await.expect("ack");
        consumer.shutdown().await.expect("consumer shutdown");
        queue.shutdown().await.expect("shutdown");
    }

    let queue = open(dir.path()).await;
    let stored: Vec<(u64, Vec<u8>)> = queue
        .stored_messages(LETTERS)
        .await
        .expect("read")
        .into_iter()
        .map(|(_, offset, message)| (offset, message.payload))
        .collect();
    let written: Vec<(u64, Vec<u8>)> = (0..100u32)
        .map(|body| (u64::from(body), body.to_be_bytes().to_vec()))
        .collect();
    assert_eq!(stored, written, "every message, each at its own offset");
    queue.shutdown().await.expect("shutdown");
}
