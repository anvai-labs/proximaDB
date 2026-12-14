"""Create private Garage inputs including trusted data validators from the PUTs."""

import argparse
import json
import re
from pathlib import Path

MAX_INPUT_BYTES = 64 << 10
MAX_DATA_FILES = 256


def read_input(path):
    with path.open("rb") as stream:
        raw = stream.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError("oversized Garage input")
    return raw


def distinct_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate Garage input key")
        result[key] = value
    return result


def upload_once(client, tags, bucket, key, path):
    uri = f"s3://{bucket}/{key}"
    if uri in tags:
        raise ValueError("duplicate data key")
    if "/data/" in key and len(tags) >= MAX_DATA_FILES:
        raise ValueError("too many Garage data files")
    with path.open("rb") as body:
        receipt = client.put_object(Bucket=bucket, Key=key, Body=body, IfNoneMatch="*")
    if "/data/" in key:
        # The fixture uses single-part PUTs. Do not learn a tag from the
        # object later or interpret the tag as a digest of the input.
        tag = receipt.get("ETag")
        if not isinstance(tag, str) or not re.fullmatch(r'"[a-fA-F0-9]{32}"', tag):
            raise ValueError("missing strong single-part publication response")
        tags[uri] = tag


def main():
    # Use the locked pgdatalake publisher for all Iceberg layout decisions.
    import boto3
    from botocore.config import Config
    from layouts import publish

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("client", type=Path)
    p.add_argument("scale", type=int, choices=(1, 10))
    args = p.parse_args()
    cfg = json.loads(read_input(args.client), object_pairs_hook=distinct_keys)
    endpoint = cfg["endpoint"]
    bucket = cfg["bucket"]
    port = re.fullmatch(r"http://127\.0\.0\.1:([0-9]{1,5})", endpoint)
    if not port or not 0 < int(port[1]) <= 65535 or bucket != "published-inventory":
        raise ValueError("requires the private loopback publication fixture")
    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name="garage",
        aws_access_key_id=cfg["key"],
        aws_secret_access_key=cfg["secret"],
        config=Config(
            s3={"addressing_style": "path"},
            proxies={},
            request_checksum_calculation="when_required",
        ),
    )
    validators = {}

    def upload(key, path):
        upload_once(client, validators, bucket, key, path)

    fixture = publish(
        args.source, args.output.resolve(), bucket, f"scale-{args.scale}a", upload
    )
    if len(validators) != fixture["files"] or not validators:
        raise ValueError("incomplete data publication")
    fixture.update(storage_endpoint=endpoint, data_validators=validators)
    raw = json.dumps(fixture, indent=2).encode()
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError("oversized Garage publication")
    with (args.output / "fixture.json").open("xb") as stream:
        stream.write(raw)
    print("published", len(validators), "validated data files")


if __name__ == "__main__":
    main()
