# A WAL file cannot be read

The server does not start and exits with code 1. Its error names every WAL file that it
cannot read. Opening the directory for writing with the embedded library fails with the same
error; the steps below are the same, with "open" in place of "start".

## The error

```text
2 WAL file(s) cannot be read. These files and the data of their collections were not changed.
  file:///data/wal/42/wal/<name>.bcwal: collection 'docs' (id 42), tenant 'acme': WAL payload checksum mismatch at …
  file:///data/wal/42/wal/<other name>.bcwal: collection 'docs' (id 42), tenant 'acme': …
They hold acknowledged writes: do not delete them. What to do: docs/04-operations/unreadable-wal.md
```

It is on stderr and in the log. Each line has the whole path or object key, the collection,
its tenant and the cause. Each file holds one write request of one collection. No other
collection and no other tenant has data in it.

No collection is served until every named file can be read or is out of the way. The server
does not leave a file out by itself, because the writes in it were acknowledged. Starting
again is safe. A start that fails here, or an open of the embedded library, may already have
flushed the WAL of other collections, as every start does.

If the error says `cannot list the WAL directory …`, no file is named: a folder of the log
could not be listed, for want of access or credentials, or after a time-out. Nothing was
changed. Repair the cause and start again, and do not move or delete anything in that folder.
The steps below are for a file that the error names.

## Not this error: rows that cannot be written

If the error says `was read, but its … row(s) could not be written to its storage`, the WAL
files are intact and nothing on this page applies. Do not move or delete them: they hold the
rows. Repair the cause at the end of the line, for example a full disk, or start a version that
can write these rows. The next start writes them.

## First look at the cause

Not every cause is a damaged file. If the file itself may be whole, leave it where it is,
repair the cause and start again:

- **no access, a time-out, a network or disk error:** repair the permission, the credentials or
  the storage.
- **`encrypted WAL object has no configured encryption layer`**, or a decryption error: start
  with the key that the file was written with.
- **`unsupported WAL envelope version`:** a newer server wrote the file. Start that version.

A checksum that does not match, a truncated file and records that cannot be decoded are
damage.

A file that a killed server left cut off, from a version before 0.8.1, is one of these files: it
is not removed for you. Its write was not answered, but nothing in the file tells it from an
answered write that was damaged later: treat it as acknowledged. From 0.8.1 a batch file appears under its
name whole or not at all.

## What you may do

Keep the server stopped during these steps.

### Put back a whole copy

<!-- The step is run by wal_fsync_crash_recovery.rs: a_whole_copy_of_an_unreadable_wal_file_can_be_put_back. -->
If you have a copy of this file, from a backup or a snapshot of the volume, put it back under
exactly the same path and name. The name must stay: the server compares it with the contents.
Nothing is lost with a `.bcwal` file, because the server writes it once and does not change it. A
segment `wal_….log` grows: a copy that was made before its last write lacks the later ones.

### Move the file aside

Without a copy, move each named file, and only those, to a folder outside every storage root of
the server. Make one new folder for each collection, graph or log, and never use one for two of
them: every log has a segment `wal_00000000.log`, and the second would replace the first. `mkdir`
without `-p` fails if the folder is there, and `mv -n` replaces no file. Do not use `/tmp` or
`/var/tmp`, which the system cleans up.

<!-- The commands below are run as written, with their two paths replaced by the test's, by
wal_fsync_crash_recovery.rs: unreadable_wal_files_are_named_and_can_be_moved_aside. -->

```bash
mkdir -p /srv/proximadb-unreadable
mkdir /srv/proximadb-unreadable/collection-42
mv -n '/data/wal/42/wal/<name>.bcwal' /srv/proximadb-unreadable/collection-42/
ls -l '/data/wal/42/wal/<name>.bcwal' /srv/proximadb-unreadable/collection-42/
```

`ls` reports the old path as missing and lists the file in the new folder. If it lists the file
in both places, another file was in the way: `mv -n` then leaves it where it is, without an
error. Give the file a folder of its own and move it again.

<!-- Run once before the release on a local S3 emulator, by hand, with these commands and a server
built with the `aws` feature: a start refused with both objects named, the four commands for each, a
start after. No test in this repository runs them. -->
On an object store, copy the object to a key outside the server's prefixes, check the copy,
then delete the original. The first command must list nothing, because a copy replaces an object
of the same name:

```bash
aws s3 ls 's3://other-bucket/proximadb-unreadable/collection-42/'
aws s3 cp 's3://bucket/collections/42/wal/<name>.bcwal' 's3://other-bucket/proximadb-unreadable/collection-42/'
aws s3 ls 's3://other-bucket/proximadb-unreadable/collection-42/'
aws s3 rm 's3://bucket/collections/42/wal/<name>.bcwal'
```

**This loses the acknowledged writes in the file, for that collection only**, unless a flush
had already stored them. A lost write can be a delete or an update: a row that it deleted is
there again, and a row that it updated has its older value. Writes in the collection's other
files are kept.

Keep the file. Do not put it back after the server has started without it: its writes are
older than the ones made since.

## Graphs, documents, logs and metrics

Their logs are folders of segments, `wal_00000000.log` and so on. The error names the
segment and the place in it:

```text
1 graph(s) cannot be recovered.
  graph 'social': … file:///data/…/wal/wal_00000000.log cannot be read: an entry with wrong contents at byte 171. It was not changed. …
```

A graph or a store can also fail for another cause, for example a folder that cannot be made. The
error then does not name this page, and nothing on it applies.

The steps are the same: look at the cause, put back a whole copy, or else move the segment
aside. What moving it aside loses is different:

- **a graph:** every write to that graph in the segment, up to 64 MB of them. Later writes that
  need a lost node or edge are left out too, with a warning in the log.
- **`document_wal` and `observability_wal`:** the writes of *all tenants* in the segment. These
  two folders belong to the whole server. Tell every tenant.
- **a segment that also holds the creation of a namespace or a document collection:** more than
  the segment. For a namespace of logs and metrics, the next start stops at the first write of
  that namespace, also one in a later segment, and names the namespace: nothing of the log is
  served without it. To start again, put the segment back, or remove the whole
  `observability_wal` folder, which loses the logs, metrics and traces of every tenant. A
  document collection loses its entry with its
  settings; its documents in later segments are still read from the log, but requests that need
  the entry answer that the collection is not found. The first segment is the likeliest to hold
  these.

<!-- Tests that move such a segment aside, each with a rename of its own:
a_damaged_entry_stops_the_start_and_its_segment_stays (a graph) and
a_damaged_shared_log_stops_the_start (documents, logs and metrics). -->

### A graph's snapshot

```text
graph 'social': the snapshot file:///data/…/graphs/social/snapshots/graph_social_snapshot_….bin.zst cannot be read: …
```

With graph checkpoints on, each checkpoint writes a snapshot of the graph and then deletes the log
before it. From then on the snapshot is the only copy of those writes. A snapshot that cannot be
read, or a snapshots folder that cannot be listed, stops the start.

If you have a copy of the snapshot, put it back under the same name. **Do not move it aside and
do not delete it:** without it the server would start with a graph that lacks every write before
the last checkpoint, and answer success. Without a copy, restore the data directory from a backup,
or ask for help.

### A cut-off last entry

A last entry that a crash or a power loss cut off is normal. The server starts without it and
logs a warning with the segment and the place at each start. On a local disk, damage to exactly
the last entry of a segment looks the same, although that write may have been acknowledged. If
there was no crash and no power loss, treat this warning as damage: the segment is still there.

## The WAL manifest

```text
line 2 of the WAL manifest segment file:///data/manifest/manifest_….jsonl cannot be read: …
```

The manifest holds no rows. It says which batch files were already written to the collections'
storage, or rolled back, and must not be written again. A last line that an interrupted write cut
off on a local disk is normal: the server starts and logs a warning.

If you have a copy of this file, put it back under the same path and name. Nothing is lost: the
server writes such a file once and does not change it.

Without a copy there is no safe step on this page. **Do not move the file aside.** The server would
start, but it would take every batch that only this file marks as written for one that is not. If
the batch file is still there, its old rows are written once more. That can bring back a row that
was deleted or rolled back since, or an older value. Nothing in the log would say so. Keep the
server stopped, keep all files, and restore the whole data directory from a backup, or ask for
help.

## What not to do

- Do not delete the file, the collection's folder or the WAL folder. Other files in them
  hold writes that can be read.
- Do not delete, move or edit the WAL manifest (`manifest_*.jsonl`, `checkpoint.state`), also not after
  you moved a batch file or a segment aside: the server needs no change there when one is gone.
- Do not use these steps for other files, such as `system-catalog.wal` or the `*.wal`
  segments of SQL tables. Those hold data of many tables and tenants.
- Do not move or delete a graph's `snapshots` folder, or a file in it. After a checkpoint it is
  the only copy of the writes before that checkpoint.

## Check afterwards

1. The server starts, and `GET /health` answers with success.
1. The log has no line with `cannot be read`.
1. Read the collection that the error named, and compare it with your source of the data.
   Write the lost rows again, and repeat lost deletes.
1. Look for the reason of the damage before you go on: the disk, the volume, or a tool that
   changed the file.
