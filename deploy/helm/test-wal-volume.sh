#!/usr/bin/env bash
# Render the chart without a cluster. Requires Helm 3.
set -euo pipefail
chart="$(dirname "$0")/proximadb"
render() { helm template wal "$chart" --set persistence.enabled=true "$@"; }
refuse() {
    local expected=$1 output
    shift
    if output="$(render "$@" 2>&1)"; then
        echo "Unexpectedly rendered $*" >&2
        exit 1
    fi
    grep -Fq "$expected" <<<"$output" || { echo "$output" >&2; exit 1; }
}

local_chart="$(render)"
if grep -q PROXIMADB_OLTP_DURABLE_VOLUME <<<"$local_chart"; then exit 1; fi
for mode in local_volume object_store_serverless; do
    args=(--set proximadb.storage.objectStoreUrl=s3://bucket/db
          --set proximadb.storage.durabilityMode="$mode"
          --set proximadb.storage.dataDir=/mnt/records)
    id=(--set proximadb.durableVolume.deploymentId=42)
    control=(--set proximadb.durableVolume.controlUrl=s3://bucket/control)
    refuse deploymentId "${args[@]}" "${control[@]}"
    refuse controlUrl "${args[@]}" "${id[@]}"
    refuse persistence.enabled "${args[@]}" "${id[@]}" "${control[@]}" --set persistence.enabled=false
    args+=("${id[@]}" "${control[@]}")
    deployment="$(render "${args[@]}" --show-only templates/deployment.yaml)"
    grep -Fq 'type: Recreate' <<<"$deployment"
    grep -Fq 'persistentVolumeClaim:' <<<"$deployment"
    grep -Fq 'mountPath: /mnt/records' <<<"$deployment"
    for pair in DURABLE_VOLUME=/mnt/records DEPLOYMENT_ID=42 CONTROL_URL=s3://bucket/control; do
        grep -A1 "name: PROXIMADB_OLTP_${pair%=*}$" <<<"$deployment" | grep -Fq "value: \"${pair#*=}\""
    done
    wal=file:///mnt/records/write_buffer
    if [[ "$mode" == object_store_serverless ]]; then wal=s3://bucket/db/wal; fi
    render "${args[@]}" --show-only templates/configmap-object-store.yaml | grep -F "write_buffer_directory = \"$wal\""
done
