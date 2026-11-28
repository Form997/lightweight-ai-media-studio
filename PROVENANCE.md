# Legal Provenance & Clean-Room Audit Policy

## 1. Purpose
Lightweight Multimodal Studio enforces strict legal provenance for all external datasets, reference repositories, and runtime code so that every model trained from scratch (`init_mode="scratch"`) is free of unlicensed, non-commercial, synthetic/placeholder, or verbatim-copied dependencies.

## 2. Permissive License Allowlist (Exact SPDX)
Only the following SPDX identifiers are accepted by `studio/data/verify_sources.py` and `configs/source_manifest.schema.json`:
- `CC0-1.0`
- `PDM-1.0`
- `CC-BY-3.0`
- `CC-BY-4.0`
- `CC-BY-SA-3.0`
- `CC-BY-SA-4.0`
- `MIT`
- `Apache-2.0`
- `BSD-3-Clause`

Any license requiring `NC` (Non-Commercial), `ND` (NoDerivs), copyleft GPL/AGPL for code, `NOASSERTION`, `UNKNOWN`, `UNLICENSED`, or older `CC-BY-2.0` aggregator items is rejected automatically.

## 3. Blocked Datasets & URL Rules
`sources/blocked_patterns.json` blocks:
- **Known trap datasets**: `MAESTRO` (`CC-BY-NC-SA-4.0`), `MTG-Jamendo` (`CC-BY-NC-SA-4.0`), `dSprites` (`CC-BY-NC-ND-4.0`), and `GTZAN` (uncleared commercial audio).
- **Fake/placeholder URLs & insecure schemes**: any `http://`, `ftp://`, `mock://`, `local://`, `file://`, `data:`, or substrings such as `example.com`, `placeholder`, `fake`, `dummy`, `synthetic_url`, `todo`, `tbd`.
- **Unlisted domains**: `canonical_url` hostnames must belong to the explicit Domain Allowlist in `configs/source_manifest.schema.json`.

## 4. Per-Item Aggregator Filtering
Mixed-license aggregators (Wikimedia Commons `extmetadata`, Openverse API `license` + `license_version`, FMA `tracks.csv`, Open Images `License` column) must be filtered per item via `filter_aggregator_items(...)`. Items lacking an allowlisted SPDX license are quarantined and excluded before download or ingestion.

## 5. Cryptographic Provenance Chain (`ingest_receipt.json`)
- Every downloaded dataset file in `data/verified_raw/` must have a matching record in `sources/manifest.json` and `sources/ingest_receipt.json` containing `canonical_url`, `http_status == 200`, non-empty `etag` or `last_modified`, `retrieved_at_utc`, byte count, and exact streaming `sha256`.
- Every `reference_repo` entry must specify `usage_scope = "architecture_study_only"`, a 40-character verified `commit_sha`, and a verified permissive SPDX license. (`unnir/cVAE` declares `MIT` in `README.md` rather than a standalone `LICENSE` file; the other 7 reference repos include formal `LICENSE` files.)

## 6. Clean-Room Code Originality Policy
`studio/data/check_code_originality.py` parses every `.py` file under `studio/` using Python's `ast` module, strips docstrings/comments, normalizes local variables/arguments/literals while preserving standard PyTorch/stdlib structural idioms, exempts trivial `< 15`-token functions and universal boilerplate idioms, and computes 5-gram shingle Jaccard similarity and longest consecutive normalized AST token overlap against precomputed hashed/normalized signature files in `sources/reference_signatures/`.
- **Hard-fail thresholds**: `Jaccard >= 0.35` OR `max_consecutive_tokens >= 12`.
- **Warning threshold**: `Jaccard >= 0.20`.
- **Governance cross-check**: Both `ATTRIBUTION.md` and `PROVENANCE.md` must exist and reference every `reference_repo` URL and SPDX license in `sources/manifest.json`.

## 7. Offline Verification Rule
In offline mode (`--offline` or `OFFLINE_MODE=1`), `verify-sources` and `verify-offline` open zero external network sockets and validate all cached dataset files strictly against `sources/manifest.json`, `sources/ingest_receipt.json`, and local SHA-256 digests.
