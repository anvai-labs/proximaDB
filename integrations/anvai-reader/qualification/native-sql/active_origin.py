"""A synthetic, loopback-only S3 range fixture for controlled cold reads."""

import json
import os
import re
from contextlib import contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock, Thread
from urllib.parse import unquote, urlsplit

from report import require
from runner import fresh, write_json


def publication_keys(scale, files):
    prefix = f"/published-inventory/scale-{scale}a/"
    data = {prefix + f"data/{i:06d}.parquet" for i in range(files)}
    names = ["table.metadata.json", "list-001.avro",
             *(f"m-001-{i:06d}.avro" for i in range(files))]
    metadata = {prefix + "metadata/" + name for name in names}
    return data, metadata


class RangeGate:
    """Hold half a column range. By default interrupt it on release."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.lock = Lock()
        self.get_count = 0
        self.requests = []
        self.complete = False
        self.pause_retry = False
        self.retry = Event()
        self.resume_retry = Event()
        self.retry_sent = Event()
        self.probed = Event()
        self.partial = Event()
        self.release = Event()
        self.expired = Event()
        self.held = None

    def send_body(self, stream, key, data):
        # A 2xx header does not prove a successful body write. Client-side
        # completion is verified independently through the native EOF.
        require(stream.write(data) == len(data), "short response write")
        if self.pause_retry and key == self.held and self.retry.is_set():
            stream.flush()
            self.retry_sent.set()

    def arm_pair(self):
        # Only between hosts, when no handler is using the previous gate.
        with self.lock:
            require(not self.requests and not self.expired.is_set(), "unclean origin")
            self.held = None
            self.complete = True
            self.partial.clear()
            self.probed.clear()
            self.release.clear()

    def take_requests(self):
        with self.lock:
            requests, self.requests = self.requests, []
            return requests

    def claim(self, path, start, stop):
        with self.lock:
            self.requests.append((path, start, stop))
            if self.held and path == self.held[0] and start == 0 and 0 < stop <= 2048:
                self.probed.set()
            lower, upper = self.chunks.get(path, (0, 0))
            if not (lower <= start < stop <= upper) or stop - start < 2:
                return False
            key = (path, start, stop)
            if self.held is None:
                self.held = key
                return True
            if not self.pause_retry or key != self.held:
                return False
            self.retry.set()
        # The controller drains requests under the same lock. Wait outside
        # it and keep the survivor blocked until the failed meter is visible.
        if not self.resume_retry.wait(45):
            self.expired.set()
        return False


def identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def handler(objects, gate):
    class Origin(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, *_):
            pass

        def do_GET(self):
            # Count even requests that fail before range registration.
            with gate.lock:
                gate.get_count += 1
            if self.path not in objects:
                self.send_error(404)
                return
            path, tag, original = objects[self.path]
            if self.headers.get("If-Match") != tag and (
                self.path.endswith(".parquet") or "If-Match" in self.headers
            ):
                self.send_error(412)
                return
            with path.open("rb") as source:
                current = os.fstat(source.fileno())
                if identity(current) != original:
                    self.send_error(412)
                    return
                size = current.st_size
                start, stop = 0, size
                request = self.headers.get("Range")
                if request is not None:
                    match = re.fullmatch(r"bytes=(\d+)-(\d+)", request)
                    if not match:
                        self.send_error(416)
                        return
                    start, last = map(int, match.groups())
                    stop = min(last + 1, size)
                    if start >= stop:
                        self.send_error(416)
                        return
                source.seek(start)
                data = source.read(stop - start)
            require(len(data) == stop - start, "incomplete synthetic object")
            hold = gate.claim(self.path, start, stop)
            self.send_response(206 if request else 200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("ETag", tag)
            self.send_header("Last-Modified", "Wed, 01 Jan 2025 00:00:00 GMT")
            if request:
                self.send_header("Content-Range", f"bytes {start}-{stop-1}/{size}")
            self.end_headers()
            if hold:
                self.wfile.write(data[:len(data)//2])
                self.wfile.flush()
                gate.partial.set()
                if not gate.release.wait(45):
                    gate.expired.set()
                elif gate.complete:
                    self.wfile.write(data[len(data)//2:])
                    return
                self.close_connection = True
                return
            gate.send_body(self.wfile, (self.path, start, stop), data)

    return Origin


@contextmanager
def origin(root, folder, scale, *, gate_type=RangeGate):
    # This is the same publisher used by garage_publish.py. Only the sink
    # changes. Never derive a local filesystem path from a request.
    import pyarrow.parquet as pq
    from layouts import publish

    raw = json.loads((root / f"sf{scale}-bindings.json").read_bytes())
    uri = urlsplit(raw["store_sales"]["metadata_uri"])
    require(uri.scheme == "file" and not uri.netloc, "need local test data")
    objects, tags, chunks, footers = {}, {}, {}, {}

    def register(key, path):
        name = "/published-inventory/" + key
        require(name not in objects, "duplicate publication key")
        tag = '"' + sha256(path.read_bytes()).hexdigest()[:32] + '"'
        objects[name] = (path, tag, identity(path.stat()))
        if name.endswith(".parquet"):
            tags["s3:/" + name] = tag
            with pq.ParquetFile(path) as parquet:
                footers[name] = parquet.metadata.serialized_size
                index = parquet.schema.names.index("ss_ticket_number")
                column = parquet.metadata.row_group(0).column(index)
                start = (column.dictionary_page_offset if column.has_dictionary_page
                         else column.data_page_offset)
                chunks[name] = (start, start + column.total_compressed_size)

    layout = folder / f"layout-{scale}a"
    fixture = publish(Path(unquote(uri.path)), layout, "published-inventory",
                      f"scale-{scale}a", register)
    gate = gate_type(chunks)
    gate.footer_sizes = footers
    gate.file_sizes = {key: path.stat().st_size for key, (path, _, _) in objects.items()
                       if key in chunks}
    with ThreadingHTTPServer(("127.0.0.1", 0), handler(objects, gate)) as server:
        endpoint = f"http://127.0.0.1:{server.server_port}"
        fixture.update(storage_endpoint=endpoint, data_validators=tags)
        write_json(layout / "fixture.json", fixture)
        fresh(folder / "garage")
        write_json(folder / "garage/client.json",
                   dict(endpoint=endpoint, key="fixture", secret="fixture"))
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield gate
        finally:
            gate.release.set()
            gate.resume_retry.set()
            server.shutdown()
            thread.join()
