# Release procedure: one tag `vX.Y.Z`, every registry, one version

| Field | Value |
|---|---|
| Status | **Active.** Adopted 2026-10-15 ([TD-RELTAG-1](../../10-quality/td/archive/TD-RELTAG-1-one-release-tag-for-every-registry.adoc)); first release under it is 0.4.1. |
| Applies to | Every product release: GitHub Release binaries, crates.io, npm, PyPI |
| Enforced by | `scripts/version-sync.sh check-tag` (run by both release workflows before any build); `scripts/check_release_build_features.py` (CI); `scripts/check_release_smoke.py` (CI: the release-evidence contract) |
| Related | [Branch promotion procedure](PROMOTION_PROCEDURE.adoc) — how the release commit reaches `main` (Asciidoc, not rendered on the docs site) |

## The rule

**One tag `vX.Y.Z` releases every artifact, and every package carries the
identical version `X.Y.Z`.** There is no per-registry tag (`python-v*` is
retired; the old `python-v0.2.2` / `python-v0.3.0` tags are history) and no
per-package version hold.

| Registry / artifact | Workflow (trigger) | Version source | Gate |
|---|---|---|---|
| GitHub Release: server binaries, RPM/DEB/MSI, sdist | `release.yml` (`vX.Y.Z`) | `Cargo.toml` `[package]` / `[workspace.package]` | `prepare`: `version-sync.sh check-tag` |
| crates.io `proximadb-sdk` | `release.yml` (`vX.Y.Z`, stable only) | `clients/rust/Cargo.toml` | `prepare` gate + per-job assert before `cargo publish` |
| npm `@anvailabs/proximadb-client` | `release.yml` (`vX.Y.Z`, stable only) | `clients/nodejs-embedded/package.json` | `prepare` gate + per-job assert before `npm publish` |
| PyPI `proximadb` | `release-python.yml` (`vX.Y.Z`, stable only) | `clients/python/pyproject.toml` | `version-gate`: `version-sync.sh check-tag` |
| PyPI `proximadb_embedded` | `release-python.yml` (`vX.Y.Z`, stable only) | root `pyproject.toml` (maturin) | `version-gate`: `version-sync.sh check-tag` |
| Homebrew `anvai-labs/tap/proximadb` (Linux x86_64 only) | `release.yml` `update-homebrew` (stable only): PR to `anvai-labs/homebrew-tap`, merged after the tap's `CI Success` | url + sha256 rendered by `scripts/release_homebrew_formula.py` from `SHA256SUMS.txt` and the downloaded archive | needs the `HOMEBREW_TAP_TOKEN` secret (fine-grained PAT on `anvai-labs/homebrew-tap`: Contents + Pull requests read/write); without it the tap's 6-hourly `update-data-tools` workflow opens the same PR |
| TestPyPI (advisory) | `release-python.yml` (any `vX.Y.Z[-pre]`, or dispatch) | as above | as above |

A tag with a hyphen (`v0.5.0-rc.1`) is a pre-release in both workflows: it builds
everything and creates a pre-release GitHub Release and a TestPyPI upload, but
never publishes to crates.io, npm or PyPI.

The two workflow files stay separate on purpose. Trusted publishing (OIDC) is
bound to the **file name**: npm to `release.yml` (environment `npm`), PyPI to
`release-python.yml` (environments `pypi`, `testpypi`). Renaming or merging them
breaks publishing until the owner re-registers on npmjs.com / pypi.org.

## Cutting a release

### Before the bump

Two rules, both paid for while cutting 0.8.0, where the first runs of the
engines against an S3-compatible store were made on release day and found
several faults in one morning (the release was held twice, and known limits
were added to the notes after the bump):

- **Run every engine on object storage.** Before the bump PR is opened, the
  end-to-end tests of every engine that the release offers (create, read by id,
  scan, search, `UPDATE` and `DELETE` over SQL and REST, flush, restart,
  compaction) have passed on local disk **and** on an S3-compatible store, and
  a row holding a value of every kind has been written, flushed, read back
  after a restart and compared. Until CI has a lane for this, run it by hand
  and name the runs in the bump PR.
- **The list closes at the bump.** What goes into the release is fixed when the
  bump PR merges. A fault found later goes into the next patch release, with
  one line in the published release description, unless it is on the default
  engine and loses data or returns a wrong answer, or it stops the server. Only
  the owner reopens the list.

### The steps

1. **Bump every manifest in one PR** (to `develop`, promoted per the
   [promotion procedure](PROMOTION_PROCEDURE.adoc)):

   ```bash
   bash scripts/version-sync.sh set X.Y.Z     # all manifests + lockfiles (cargo update -w --offline)
   bash scripts/version-sync.sh check-tag vX.Y.Z
   ```

   `set` does not write the two generated files that carry the version, the
   OpenAPI spec (`info.version`) and the generated Rust client. Regenerate
   them with the two commands `set` prints; `check` and `check-tag` fail until
   they agree.

   Pick a version unused on **every** registry: check crates.io, npm and both
   PyPI projects. A version consumed on any one of them (even by a failed or
   partial release) is burned for all of them; move to the next patch.

   The same PR adds the written notes, `docs/release-notes/vX.Y.Z.md`. Their
   summary carries one line that names the roadmap gates the release closed
   (G1 to G4, `docs/current/ROADMAP.adoc`), or says "closes no gate". The
   GitHub release body that `release.yml` generates is install instructions
   only and does not replace this line.

   A sentence in the notes or the CHANGELOG about behaviour rests on a run of
   the path a user takes (pgwire, REST), not on a test of an inner function,
   and says which it was. A known limit cites a TD only if that TD is filed on
   `develop`: `make doc-references-check` fails a PR whose notes name, outside
   inline code, a TD that is not filed.

2. **Dry-run before tagging** (no publishing):

   ```bash
   gh workflow run release.yml        --ref main -f version=X.Y.Z -f dry_run=true
   gh workflow run release-python.yml --ref main -f dry_run=true
   ```

3. **Push ONE tag** on the promoted `main` commit:

   ```bash
   git tag vX.Y.Z <main-sha> && git push origin vX.Y.Z
   ```

   Both `release.yml` and `release-python.yml` start. If the tag disagrees with
   any manifest, both fail in their gate job with nothing built or published.
   Fix by bumping in a PR and tagging the new commit; never move a tag that
   already produced a GitHub Release.

4. **Verify.** `release.yml`'s `Verify Release` checks crates.io and npm serve
   `X.Y.Z`; its last job, `Release Smoke (evidence)`, then runs
   `release-smoke.yml` (see [Release evidence](#release-evidence)). The release
   is done when that job is green and the run carries the
   `release-evidence-vX.Y.Z` artifact.

## Re-running a partial release

PyPI (`skip-existing`) and npm (a registry probe before `npm publish`) are
idempotent. crates.io is not: a re-run of `publish-crates` after a successful
upload fails on the duplicate, which is harmless (the version is live). Re-run
the failed jobs of the tag's run; do not push a second tag for the same version.

## Release evidence

A release is finished only when it has **evidence** for two claims, produced by
[`.github/workflows/release-smoke.yml`](https://github.com/anvai-labs/proximaDB/blob/develop/.github/workflows/release-smoke.yml)
from the published artifacts themselves (never from the release workflow's own
say-so):

| Claim | Job | What it checks |
|---|---|---|
| (A) built from a QA-proven tree | `provenance` | `vX.Y.Z` -> commit on `main`; it is the merge commit of a merged `qa` -> `main` PR; the `qa` head has the **same git tree** as the tag; a building Pre-Release CI run passed on it (`scripts/await_prerelease_ci.sh`); `CI Success` passed on the `qa` push run **and** on the qa -> main PR run |
| (B) Docker Hub image | `docker` | pull `<image>:X.Y.Z`; its `org.opencontainers.image.revision` has the tag's tree; the pulled digest is the hub's; a surviving `tree-<tree>` tag points at the same manifest; `/health` reports `X.Y.Z`; `scripts/mvp_smoke.py` |
| (B) GitHub Release binary | `binary` | download the linux x86_64 archive; `sha256sum -c` against both the `.sha256` and `SHA256SUMS.txt`; `proximadb-server --version`; start it on a temp data dir (shipped config, relocated); `scripts/mvp_smoke.py` |
| (B) every GitHub Release asset | `packages` | `sha256sum -c` over the whole `SHA256SUMS.txt`, and every published asset must be listed in it; `.deb` installed with apt on Ubuntu 20.04/22.04/24.04 and Debian 11/12, `.rpm` with dnf on Rocky Linux 8 and 9 and Fedora 41 -- each then `proximadb-server --version`, a server start on the installed `/etc/proximadb/config.toml`, and `/health` at the release version (`scripts/release_smoke/package_smoke.sh`); the embedded sdist on the Release is byte-identical to PyPI's |
| (B) Windows zip + MSI | `windows` (windows-latest) | sha256 against `SHA256SUMS.txt`; zip `proximadb-server.exe --version`; `msiexec /qn` install, then `--version` from `Program Files\ProximaDB` |
| (B) PyPI `proximadb` + `proximadb_embedded` | `python` (3.11, 3.12) | fresh venv, `pip install --no-cache-dir`, `importlib.metadata.version == X.Y.Z`; SDK create / insert / search / delete against the released image; embedded graph + typed-property roundtrip |
| (B) npm `@anvailabs/proximadb-client` | `npm` | `npm install` into a temp project; installed version; health / create / insert / search / delete through the CommonJS entry; health through the ESM (`import`) entry |
| (B) crates.io `proximadb-sdk` | `rust` | temp crate with `proximadb-sdk = "=X.Y.Z"` (lockfile must say crates.io); health / create / insert / search / delete against the released image |
| (B) Homebrew | `homebrew` | the tap formula exists, references `vX.Y.Z`, and every release url's `sha256` equals `SHA256SUMS.txt` |

`summary` writes one table to the run summary and uploads
`release-evidence-vX.Y.Z.json`; it fails unless **every** job succeeded (a
skipped job is missing evidence, not a pass). Every step fails hard (no
`|| true`, no `continue-on-error`) and registry propagation is a bounded wait
(`scripts/release_smoke/await_url.sh`, `retry.sh`).

**Overrides (documented, never silent).** The provenance checks stay strict.
The only exception is a CI verdict (`qa_push_ci`, `qa_pr_ci`) that failed for a
reason the release owner reviewed and accepted, such as a runner killed by
infrastructure. It is accepted only when
[`ci/release-overrides.toml`](https://github.com/anvai-labs/proximaDB/blob/develop/ci/release-overrides.toml)
records `version`, `check`, `reason`, `approver`, `evidence` (a URL that must
name the failed run's id), `followup` and `recorded`. Such a release is reported
as **OVERRIDDEN**, never as passed: the check row, the job row and the overall
verdict all say so, and `release-evidence-vX.Y.Z.json` carries `passed: false`,
`accepted: true` and the override record. Structural checks (tag on `main`,
qa -> main merge, tree equality, Pre-Release CI) cannot be overridden. A stale
entry (the check now passes) or one that names a different run is itself a
failure. The file is read from the ref the workflow runs on, so an override
recorded after the release takes effect by re-running the evidence on demand
(below) from `develop`.

**How it runs.** `release.yml` calls it as its final job (`workflow_call`), so a
red smoke makes the release run red; a `workflow_run` trigger could not, so
there is none. It also runs on a manually published GitHub Release, and on
demand for any past release:

```bash
gh workflow run release-smoke.yml -f version=X.Y.Z
```

Every smoke script lives in `scripts/release_smoke/` and runs locally against
the real registries with the same arguments. The contract (every published
channel smoked, fail-hard, provenance, aggregation, the `release.yml` hook) is
guarded by `scripts/check_release_smoke.py` (`make release-evidence-contract-check`,
part of `make work-commit-check`, and the CI `Deterministic Commit Contract` job).
A new publish channel in `release.yml`, `release-python.yml` or
`publish-image.yml` fails that guard until it has a smoke job.

**First run, v0.4.1 (2026-10-17, from a workstation).** Red, on real defects:
the qa -> main PR #2053 was merged over a red `CI Success` (a `Feature Matrix
(enterprise-catalogs)` runner shutdown, exit 143; recorded in
`ci/release-overrides.toml` as an owner-authorized override, so provenance now
reports OVERRIDDEN); the released image and binary both fail `mvp_smoke.py` --
a deleted record is still returned by a **filtered** vector search (any
collection; unfiltered search, filtered scan and get-by-id are correct); the
npm package's ESM entry (`exports.import` -> `dist/index.mjs`) does not exist
in the tarball, so `import` fails for every ESM consumer (fixed after 0.4.1: an
ESM wrapper over the CommonJS build, gated by `tests/package_entry.test.ts`
against `npm pack`); and the Homebrew tap had no `proximadb` formula
(`release.yml`'s `update-homebrew` only uploaded an unpinned formula, with
macOS urls for archives never built, as a workflow artifact). The tap formula
was added by hand on 2026-10-17 and now passes; `update-homebrew` publishes it
for later releases. The PyPI, crates.io and npm-CommonJS smokes passed. The `packages` job (added after review) is red on one more real
defect: the `.el8.rpm` does not run on Rocky Linux 8 (no `libssl.so.3`) or 9
(the binary needs `GLIBC_2.35`), and the `.deb` does not run on Ubuntu 20.04 or
Debian 11 -- the binaries were built on Ubuntu 22.04 against its glibc and
OpenSSL 3. All six assets match `SHA256SUMS.txt`, and the Release's embedded
sdist is identical to PyPI's. Fixed for later releases: the Linux binaries
are now built in the manylinux_2_28 container (glibc 2.28) with OpenSSL
vendored (`scripts/build_portable_linux.sh`, server feature
`vendored-openssl`), and `scripts/check_linux_portability.sh` gates the
archive, the `.rpm` and the `.deb` in `release.yml`; minimums are in the
[install guide](../../01-quick-start/install.md).

## Withdrawing or rolling back a bad artifact

A red release smoke after publication is visible but not a rollback. Decide first whether
the artifact is **broken** (cannot serve, wrong arch, data-destroying) or **mislocated**
(works, wrong place — the v0.5.0 MSI): pulling beats annotating only for the broken class.
Per-registry reality — none of these undo a download that already happened:

* **GitHub Release assets** (tarballs, .rpm, .deb, .msi, sdist, SHA256SUMS): delete the
  asset from the release. Tags are ordinary annotated objects (no protection ruleset at the
  time of writing — adding one for `v*` is an open item), so also verify the tag still
  points at the intended qa→main merge (`git rev-parse <tag>` vs the PR head) before any
  re-push; a re-run of `create-release` regenerates the body from the in-repo template and
  drops hand-added notes — keep known-issue notes in the template fragment, not only on
  the release object.
* **PyPI**: maintainers CAN delete a release or a file (pull the wheel if it is
  broken — do not let immutability folklore stop a pull); what is impossible is re-uploading
  the same filename+version, so the fix ships as `<version>.post1`. Yanking (with a note)
  is the softer action: it hides the version from new resolves without breaking existing
  lockfiles.
* **crates.io**: no deletion and no un-yank; `cargo yank <crate>@<version>` hides it from
  new resolves. A replacement cannot ride semver build metadata (`+rev` — cargo ignores it
  in resolution); bump the patch version instead.
* **npm**: `npm unpublish` works within the 72-hour window and only if no dependents;
  afterwards `npm deprecate <pkg>@<version> "use <fix version>"`. OIDC-published versions
  carry provenance for the old version; a re-publish under the same version is impossible.
* **Homebrew tap**: revert the formula commit in the tap repo (the workflow pushes
  `url`+`sha256` per release; the smoke's homebrew leg asserts them against the release
  asset, so revert in the same order you pull the asset).
* **Docker Hub**: tags are mutable — re-push the fixed image under the same tag and, if
  the bad digest was pulled, note the fixed digest. `docker tag <fixed> <repo>:<version>`
  from the re-run's `publish-image` job.
* **Order**: pull/annotate the GitHub asset first (it is the funnel every install doc
  cites), then deprecate the registry versions, then the tap, then Docker. File the
  follow-up TD against the smoke lane that missed it before closing.

The upgrade notes in CHANGELOG.md carry the data-format constraints (e.g. v0.4.x rollback
is unsupported once the format-2 truncator has run); a binary rollback is never a data
rollback — restore from the pre-upgrade backup taken per those notes.
