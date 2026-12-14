//! Loopback-only opt-in tests using the production cloud clients and real
//! Parquet. The fixture owns the bucket and disposes of it after the test.
use crate::storage::persistence::filesystem::{
    FileSystem, PinnedObject, parquet_async_reader::FileSystemParquetReader,
};
use futures::TryStreamExt;
use parquet::arrow::{ParquetRecordBatchStreamBuilder, async_reader::AsyncFileReader};
use std::{env, sync::Arc};

fn endpoint(name: &str) -> String {
    let endpoint = env::var(name).expect("set the disposable loopback emulator endpoint");
    let port = endpoint
        .strip_prefix("http://127.0.0.1:")
        .expect("loopback endpoint required");
    assert!(port.parse::<u16>().unwrap() > 0);
    endpoint
}

async fn published_pin(fs: &dyn FileSystem, path: &str, size: u64) -> PinnedObject {
    if let Some(key) = path.strip_prefix("gs://") {
        let (bucket, object) = key.split_once('/').unwrap();
        let base = endpoint("PROXIMADB_GCS_ENDPOINT");
        let object = object.replace('/', "%2F");
        let response: serde_json::Value = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap()
            .get(format!("{base}/storage/v1/b/{bucket}/o/{object}"))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        let generation = response["generation"].as_str().unwrap().parse().unwrap();
        return PinnedObject::generation(path, size, generation).unwrap();
    }
    let tag = fs.metadata(path).await.unwrap().etag.unwrap();
    PinnedObject::etag(path, size, &tag).unwrap()
}

async fn check(fs: Arc<dyn FileSystem>, root: &str) {
    let path = format!("{root}/conditional/{}.parquet", uuid::Uuid::new_v4());
    let (mut bytes, expected) = super::tests::sample_parquet();
    let size = bytes.len() as u64;
    fs.write_if_absent(&path, &bytes, None).await.unwrap();
    let pin = published_pin(fs.as_ref(), &path, size).await;
    let mut reader = FileSystemParquetReader::new_pinned(fs.clone(), pin.clone());
    let batches: Vec<arrow::record_batch::RecordBatch> =
        ParquetRecordBatchStreamBuilder::new(reader.clone())
            .await
            .unwrap()
            .build()
            .unwrap()
            .try_collect()
            .await
            .unwrap();
    assert_eq!(
        arrow::compute::concat_batches(&expected.schema(), &batches).unwrap(),
        expected
    );
    assert_eq!(&reader.get_bytes(0..4).await.unwrap()[..], b"PAR1");
    bytes[..4].copy_from_slice(b"DIFF");
    fs.write(&path, &bytes, None).await.unwrap();
    assert!(reader.get_bytes(0..4).await.is_err());
    let mut reader = FileSystemParquetReader::new_pinned(fs.clone(), pin.clone());
    assert!(
        reader
            .get_byte_ranges(vec![0..4, size - 8..size])
            .await
            .is_err()
    );
    let fresh = published_pin(fs.as_ref(), &path, size).await;
    assert_ne!(pin.condition(), fresh.condition());
    assert_eq!(&fresh.read(fs.as_ref(), 0..4).await.unwrap()[..], b"DIFF");
    fs.delete(&path).await.unwrap();
    assert!(fresh.read(fs.as_ref(), 0..4).await.is_err());
    eprintln!(
        "{root} rows={} bytes={size} stale_single=blocked stale_wave=blocked fresh=ok deleted=blocked",
        expected.num_rows()
    );
}

#[tokio::test]
#[ignore = "needs a disposable S3 emulator and bucket on loopback"]
async fn pinned_s3() {
    use crate::storage::persistence::filesystem::aws_s3::{AwsS3Config, AwsS3FileSystem};
    let bucket = env::var("PROXIMADB_S3_TEST_BUCKET").unwrap();
    let fs = AwsS3FileSystem::new(AwsS3Config {
        region: env::var("AWS_REGION").unwrap(),
        endpoint_url: Some(endpoint("AWS_ENDPOINT")),
        force_path_style: true,
        access_key_id: Some(env::var("AWS_ACCESS_KEY_ID").unwrap()),
        secret_access_key: Some(env::var("AWS_SECRET_ACCESS_KEY").unwrap()),
        session_token: None,
    })
    .await
    .unwrap();
    check(Arc::new(fs), &format!("s3://{bucket}")).await;
}

#[tokio::test]
#[ignore = "needs Azurite with a disposable proximadb-test container on loopback"]
async fn pinned_azure() {
    use crate::storage::persistence::filesystem::azure_blob::{
        AzureBlobConfig, AzureBlobFileSystem,
    };
    endpoint("AZURITE_BLOB_STORAGE_URL");
    let fs = AzureBlobFileSystem::new(AzureBlobConfig {
        use_emulator: true,
        ..Default::default()
    })
    .await
    .unwrap();
    check(Arc::new(fs), "az://proximadb-test").await;
}

#[tokio::test]
#[ignore = "needs fake-gcs-server with a disposable proximadb-test bucket on loopback"]
async fn pinned_gcs() {
    use crate::storage::persistence::filesystem::gcs_store::{GcsConfig, GcsFileSystem};
    let fs = GcsFileSystem::new(GcsConfig {
        endpoint_url: Some(endpoint("PROXIMADB_GCS_ENDPOINT")),
        anonymous: true,
        project_id: None,
    })
    .await
    .unwrap();
    check(Arc::new(fs), "gs://proximadb-test").await;
}
