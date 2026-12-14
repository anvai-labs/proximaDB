//! Diagnostic for an authorized, immutable S3 prefix of small objects.
//! Supply an S3 prefix as argv[1] and 120 distinct manifest basenames
//! on stdin. Costs 600 full GETs before provider retries. Each of the five
//! disjoint groups visits every width once, rotating which one runs first.
//! No SQL, no writes, no cache or authorization handoff between requests.

use futures::StreamExt;
use object_store::path::Path;
use proximadb_object_store::ProximaObjectStore;
use std::{collections::HashSet, io::BufRead, time::Instant};

const WIDTHS: [usize; 5] = [1, 2, 4, 8, 16];
const PER_GROUP: usize = 24;

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), &'static str> {
    let prefix = std::env::args()
        .nth(1)
        .ok_or("expected an S3 metadata prefix")?;
    let store = ProximaObjectStore::from_url(&prefix).map_err(|_| "cannot open store")?;
    if !store.supports_overlapping_gets() || store.base().as_ref().is_empty() {
        return Err("use a dedicated S3 prefix");
    }
    let n = PER_GROUP * WIDTHS.len();
    let mut seen = HashSet::new();
    let mut paths = Vec::with_capacity(n);
    for line in std::io::stdin().lock().lines().take(n + 1) {
        let line = line.map_err(|_| "cannot read input")?;
        if !line.ends_with(".avro") || line.contains('/') || !seen.insert(line.clone()) {
            return Err("expected unique Avro basenames");
        }
        paths.push(Path::parse(line).map_err(|_| "invalid basename")?);
    }
    if paths.len() != n {
        return Err("expected 120 manifest basenames");
    }

    println!("group,position,width,objects,bytes,elapsed_us");
    for (group, batch) in paths.as_chunks::<PER_GROUP>().0.iter().enumerate() {
        let mut reference = None;
        for position in 0..WIDTHS.len() {
            let width = WIDTHS[(position + group) % WIDTHS.len()];
            let mut bodies = Vec::with_capacity(PER_GROUP);
            let started = Instant::now();
            let concurrency = width.try_into().map_err(|_| "expected a nonzero width")?;
            let stream = store.get_ordered(batch.to_vec(), concurrency);
            futures::pin_mut!(stream);
            while let Some(item) = stream.next().await {
                let bytes = item.map_err(|_| "manifest read failed")?;
                if !bytes.starts_with(b"Obj\x01")
                    || bytes.len() > ProximaObjectStore::SMALL_GET_BYTES
                {
                    return Err("requires small Avro container files");
                }
                bodies.push(bytes);
            }
            let elapsed = started.elapsed().as_micros();
            if bodies.len() != PER_GROUP || reference.as_ref().is_some_and(|first| first != &bodies)
            {
                return Err("missing, changed or reordered bytes");
            }
            let bytes: usize = bodies.iter().map(|b| b.len()).sum();
            println!("{group},{position},{width},{PER_GROUP},{bytes},{elapsed}");
            if reference.is_none() {
                reference = Some(bodies);
            }
        }
    }
    Ok(())
}
