#!/usr/bin/env bash
# Start one disposable local emulator, capture measurements, then remove it.
set -euo pipefail
umask 077
if [[ $# != 4 || ! -x $3 || ! -f $3 || ! $1 =~ ^(smoke|sweep)$ || ! $2 =~ ^(garage|azurite|fake-gcs)$ ]]; then
    echo "usage: bash cloud_lab.sh smoke|sweep garage|azurite|fake-gcs TEST_BINARY OUTPUT_DIR" >&2
    exit 2
fi
mode=$1 store=$2 exe=$3 output=$4
here=$(dirname "$0")
root=target/pax-cloud
(cd "$root" && sha256sum --check - <<'DIGESTS'
d0ad618c42429e9e2261e37e7ecaf042af58e47117ad62d5935457e129d0ab21  vectors.f32
16306d7ad62b7bbf7a8c6c494504eb210c8534c547b1828b11705532ced22082  shortlist.csv
DIGESTS
)
mkdir -p "$output"
scratch=$(mktemp -d "$root/lab.XXXXXXXX")
container=
cleanup() {
    if [[ -n $container ]]; then
        docker rm -f "$container" >/dev/null
    fi
    rm -r -- "$scratch"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
launch=(docker run --detach --network bridge --cpus 3)
wait_http() {
    for _ in {1..40}; do
        if curl --noproxy '*' -s -o /dev/null --max-time 2 "http://$1/"; then return; fi
        sleep 0.25
    done
    echo "emulator did not start" >&2
    return 1
}
case "$store" in
    garage)
        cat > "$scratch/garage.toml" <<EOF
metadata_dir = "/var/lib/garage/meta"
data_dir = "/var/lib/garage/data"
db_engine = "lmdb"
replication_factor = 1
rpc_bind_addr = "127.0.0.1:3901"
rpc_public_addr = "127.0.0.1:3901"
rpc_secret = "$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
[s3_api]
s3_region = "garage"
api_bind_addr = "0.0.0.0:3900"
EOF
        container=$("${launch[@]}" --publish 127.0.0.1::3900 --memory 3g \
            --tmpfs /var/lib/garage:rw,nosuid,nodev,size=2g \
            --mount "type=bind,src=$PWD/$scratch/garage.toml,dst=/etc/garage.toml,readonly" \
            dxflrs/garage@sha256:fdb8272fcbe643eef830ee17874d5d4ed623a86501f1acbac8012583113b1c26)
        wait_http "$(docker port "$container" 3900/tcp)"
        garage=(docker exec "$container" /garage)
        node=$("${garage[@]}" status | awk '/^[0-9a-f]+ / {print $1}')
        [[ $node =~ ^[0-9a-f]+$ ]]
        "${garage[@]}" layout assign -z local -c 2G "$node"
        "${garage[@]}" layout apply --version 1
        "${garage[@]}" bucket create pax-growth
        "${garage[@]}" key create local-payload > "$scratch/access.local"
        "${garage[@]}" bucket allow --read --write --key local-payload pax-growth
        ;;
    azurite)
        container=$("${launch[@]}" --publish 127.0.0.1::10000 --memory 6g \
            --tmpfs /data:rw,nosuid,nodev,size=4g \
            mcr.microsoft.com/azure-storage/azurite@sha256:c26024d62bf4a5b88a40968afd217234c00e1fc9a4790dc6105d1ca7979f6eec \
            azurite-blob --blobHost 0.0.0.0 --skipApiVersionCheck --location /data --disableTelemetry)
        endpoint=$(docker port "$container" 10000/tcp)
        wait_http "$endpoint"
        # Reuse only the public devstoreaccount1 connection string from the existing fixture.
        connection=$(python3 - "$endpoint" <<'PY'
from pathlib import Path
import shlex, sys
lines = Path("scripts/run_cloud_emulator_tests.sh").read_text().splitlines()
line = next(s for s in lines if s.startswith("AZURITE_CONN="))
conn = shlex.split(line)[0].split("=", 1)[1].replace("127.0.0.1:10000", sys.argv[1])
if f"BlobEndpoint=http://{sys.argv[1]}/devstoreaccount1;" not in conn:
    raise ValueError("expected local Azurite fixture")
print(conn)
PY
)
        env -i PATH="$PATH" AZURE_CONFIG_DIR="$PWD/$scratch/azcli" \
            AZURE_CORE_COLLECT_TELEMETRY=0 AZURE_STORAGE_CONNECTION_STRING="$connection" \
            az storage container create --name pax-growth --only-show-errors >/dev/null
        ;;
    fake-gcs)
        container=$("${launch[@]}" --publish 127.0.0.2:80:80 --memory 6g \
            --tmpfs /storage:rw,nosuid,nodev,size=4g \
            fsouza/fake-gcs-server@sha256:797ce226d62f947c009dc40246b30cfb456b8473d8241407f9d6f2c04e4d69ef \
            -scheme http -port 80 -backend filesystem -filesystem-root /storage)
        wait_http 127.0.0.2:80
        curl --noproxy '*' -fsS -o /dev/null -H "Content-Type: application/json" \
            -d '{"name":"pax-growth"}' 'http://127.0.0.2:80/storage/v1/b?project=proximadb'
        ;;
esac

run=(python3 -B "$here/cloud_replay.py" "$exe" "$store" "$container" --garage-key "$scratch/access.local")
if [[ $mode == smoke ]]; then
    "${run[@]}" "$output/$store-smoke.csv" --smoke
    exit 0
fi
for pair in 16-1 16-2 16-3 32-2; do
    for bounds in 0-4 4-8 8-13; do
        "${run[@]}" "$output/$store-$pair-$bounds.csv" \
            --inflight "${pair%-*}" --trial "${pair#*-}" --start "${bounds%-*}" --stop "${bounds#*-}"
    done
done
