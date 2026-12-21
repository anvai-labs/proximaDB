//! Named native reads for a trusted, explicitly enrolled single-node host.
//! Tickets are selectors only. Neither a SQL string nor credentials travel here.
use super::{AuthenticatedFlightContext, TonicResult, TonicStream, flight_data_wire_bytes};
use crate::datafusion::native_tiles::NativeQuery;
use crate::metrics::consumption_metrics::EdgePolicyContext;
use crate::query::execution::native_published::Host;
use arrow_flight::{FlightData, encode::FlightDataEncoderBuilder};
use futures::{StreamExt, stream};
use sha2::{Digest, Sha256};
use std::sync::Arc;
use tokio::sync::Semaphore;
use tonic::{Response, Status};

pub(super) const PREFIX: &[u8] = b"proxima.native.v1/";

fn selector(bytes: &[u8]) -> Option<&str> {
    if !(1..=64).contains(&bytes.len())
        || !bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    {
        return None;
    }
    std::str::from_utf8(bytes).ok()
}

pub(super) struct NativeReads {
    host: Host,
    active: Arc<Semaphore>,
}

impl NativeReads {
    pub(super) fn new(host: Host) -> Self {
        Self {
            host,
            active: Arc::new(Semaphore::new(1)),
        }
    }

    pub(super) async fn read(
        &self,
        name: &[u8],
        auth: &AuthenticatedFlightContext,
        edge: EdgePolicyContext,
    ) -> TonicResult<TonicStream<FlightData>> {
        let denied = || Status::permission_denied("native read unavailable");
        // A collection-scoped capability cannot authorize a SQL plan. Journaled
        // hosts require an attempt-aware adapter before they can opt in.
        if auth.capability.is_some() || self.host.attempt_log().is_some() {
            return Err(denied());
        }
        let name = selector(name).ok_or_else(denied)?;
        let identity = proximadb_runtime::PortIdentity::from(auth).into_owned();
        let read = self.host.flight_read(&identity, name).ok_or_else(denied)?;
        let permit = self
            .active
            .clone()
            .try_acquire_owned()
            .map_err(|_| Status::resource_exhausted("native result already active"))?;
        let cancelled = read.limits.cancelled.clone();
        if cancelled() {
            return Err(denied());
        }
        let plan = NativeQuery::prepare(&read.sql, read.inputs)
            .await
            .map_err(|_| Status::failed_precondition("native read planning failed"))?;
        let schema = plan.schema();
        let output = plan.run(read.limits).await.map_err(|_| {
            if cancelled() {
                denied()
            } else {
                Status::failed_precondition("native read failed")
            }
        })?;
        if cancelled() {
            return Err(denied());
        }
        let sql = read.sql.trim().trim_end_matches(';').trim_end();
        self.host.completed(
            &identity,
            Sha256::digest(sql.as_bytes()).into(),
            &output.receipt,
        );
        // Native execution is bounded and materialized. Encode on demand, holding
        // admission until EOF or stream drop, including for an empty result.
        let mut frames = FlightDataEncoderBuilder::new()
            .with_schema(schema)
            .build(stream::iter(output.batches.into_iter().map(Ok)));
        let stream = async_stream::try_stream! {
            let _permit = permit;
            while let Some(frame) = frames.next().await {
                if cancelled() {
                    Err(denied())?;
                }
                let data = frame.map_err(|_| Status::internal("native IPC encoding failed"))?;
                edge.record_result_egress(identity.tenant_id.as_deref(), flight_data_wire_bytes(std::slice::from_ref(&data)));
                yield data;
            }
        };
        Ok(Response::new(Box::pin(stream)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_bounded_identifiers_not_sql_or_paths() {
        assert_eq!(selector(b"a-1_b"), Some("a-1_b"));
        assert!(selector(&[b'a'; 64]).is_some());
        for invalid in [
            b"".as_slice(),
            b"../table",
            b"SELECT 1",
            b"abc\0",
            &[0xff],
            &[b'a'; 65],
        ] {
            assert!(selector(invalid).is_none());
        }
    }
}
