"""Legal provenance gate for datasets and reference repositories."""

from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from studio.core.config import find_repo_root
from studio.core.manifest import sha256_file

ALLOWED_SPDX: frozenset[str] = frozenset(
    {
        "CC0-1.0",
        "PDM-1.0",
        "CC-BY-3.0",
        "CC-BY-4.0",
        "CC-BY-SA-3.0",
        "CC-BY-SA-4.0",
        "MIT",
        "Apache-2.0",
        "BSD-3-Clause",
    }
)

DEFAULT_DOMAIN_ALLOWLIST: frozenset[str] = frozenset(
    {
        "api.openverse.org",
        "cdn.freesound.org",
        "live.staticflickr.com",
        "cdn.stocksnap.io",
        "commons.wikimedia.org",
        "upload.wikimedia.org",
        "kenney.nl",
        "storage.googleapis.com",
        "github.com",
        "raw.githubusercontent.com",
        "www.openslr.org",
        "magenta.tensorflow.org",
        "www.cs.toronto.edu",
        "musopen.org",
        "archive.org",
    }
)

VALID_KINDS = frozenset({"dataset_image", "dataset_audio", "dataset_video", "reference_repo"})
VALID_MODALITIES = frozenset({"image", "audio", "video", "architecture"})
VALID_RULES = frozenset(
    {
        "uniform_pack",
        "api_filter_param",
        "extmetadata_check",
        "filter_csv_column",
        "repo_license_file",
    }
)
VALID_SCOPES = frozenset({"train_data", "eval_data", "architecture_study_only"})

_ID_RE = re.compile(r"^[a-z0-9_]{3,64}$")
_UTC_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SHA1_RE = re.compile(r"^[0-9a-f]{40}$")


_RESTRICTIVE_TOKEN_WORDS: frozenset[str] = frozenset({"nc", "nd", "gpl", "agpl", "not"})
_RESTRICTIVE_PHRASES: tuple[str, ...] = (
    "non-commercial",
    "noncommercial",
    "no derivatives",
    "no-derivatives",
    "noderivs",
    "proprietary",
    "noassertion",
    "unknown",
    "unlicensed",
    "all rights reserved",
    "not ",
)


def _has_restrictive_license_terms(raw_text: str) -> bool:
    low = (raw_text or "").lower().strip()
    if not low:
        return False
    tokens = set(re.split(r"[^a-z0-9]+", low))
    if any(tok in tokens for tok in _RESTRICTIVE_TOKEN_WORDS):
        return True
    return any(phrase in low for phrase in _RESTRICTIVE_PHRASES)


def normalize_license_spdx(raw_license: str, license_version: str | None = None) -> str:
    """Normalize aggregator license strings (Openverse, Wikimedia, CSV) to SPDX."""
    text = (raw_license or "").strip()
    if not text:
        return "UNKNOWN"
    upper = text.upper().replace("_", "-")
    ver = (license_version or "").strip()
    low = text.lower().strip()

    # Check restrictive / disallowed terms BEFORE any allowlist normalization.
    if _has_restrictive_license_terms(text):
        if low in ("by-nc", "cc-by-nc", "cc by-nc"):
            return f"CC-BY-NC-{ver}" if ver else "CC-BY-NC-4.0"
        if low in ("by-nd", "cc-by-nd", "cc by-nd"):
            return f"CC-BY-ND-{ver}" if ver else "CC-BY-ND-4.0"
        if low in ("by-nc-sa", "cc-by-nc-sa", "cc by-nc-sa"):
            return f"CC-BY-NC-SA-{ver}" if ver else "CC-BY-NC-SA-4.0"
        if low in ("by-nc-nd", "cc-by-nc-nd", "cc by-nc-nd"):
            return f"CC-BY-NC-ND-{ver}" if ver else "CC-BY-NC-ND-4.0"
        wm_restricted = re.match(r"^CC[\s-]+(BY(?:-(?:NC|ND|SA)){0,2})[\s-]+([0-9]+\.[0-9]+)$", upper)
        if wm_restricted:
            return f"CC-{wm_restricted.group(1)}-{wm_restricted.group(2)}"
        return text

    # Exact SPDX matches first
    for spdx in ALLOWED_SPDX:
        if upper == spdx.upper():
            return spdx

    # Openverse & Wikimedia exact permissive short codes (never bare substring matching)
    if low in ("cc0", "cc0-1.0", "cc0 1.0"):
        return "CC0-1.0"
    if low in ("pdm", "pdm-1.0", "public domain mark", "public domain", "pd"):
        return "PDM-1.0"

    if low in ("by", "cc-by", "cc by"):
        return f"CC-BY-{ver}" if ver else "CC-BY-4.0"
    if low in ("by-sa", "cc-by-sa", "cc by-sa"):
        return f"CC-BY-SA-{ver}" if ver else "CC-BY-SA-4.0"

    # Wikimedia LicenseShortName variations like "CC BY 4.0", "CC BY-SA 3.0", "CC-BY-2.0"
    wm = re.match(r"^CC[\s-]+(BY(?:-(?:NC|ND|SA)){0,2})[\s-]+([0-9]+\.[0-9]+)$", upper)
    if wm:
        return f"CC-{wm.group(1)}-{wm.group(2)}"

    if upper in ("MIT", "APACHE-2.0", "APACHE 2.0", "BSD-3-CLAUSE"):
        if upper in ("APACHE 2.0", "APACHE-2.0"):
            return "Apache-2.0"
        if upper == "BSD-3-CLAUSE":
            return "BSD-3-Clause"
        return "MIT"

    return text


def filter_aggregator_items(
    items: list[dict[str, Any]],
    allowed_spdx: set[str] | frozenset[str] | None = None,
    blocked_tokens: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter mixed-license aggregator records per item, quarantining disallowed ones."""
    allow = set(allowed_spdx) if allowed_spdx is not None else set(ALLOWED_SPDX)
    tokens = [
        t.upper()
        for t in (
            blocked_tokens
            or [
                "NC",
                "ND",
                "GPL",
                "AGPL",
                "NOASSERTION",
                "UNKNOWN",
                "PROPRIETARY",
                "UNLICENSED",
                "NON-COMMERCIAL",
                "NONCOMMERCIAL",
                "NO DERIVATIVES",
                "NODERIVS",
                "ALL RIGHTS RESERVED",
                "NOT",
            ]
        )
    ]
    accepted: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []

    def _matches_blocked(candidate: str) -> bool:
        upper_c = candidate.upper()
        parts = set(re.split(r"[^A-Z0-9]+", upper_c))
        if any(tok in parts for tok in tokens if len(tok) <= 4):
            return True
        if any(tok in upper_c for tok in tokens if len(tok) > 4):
            return True
        return _has_restrictive_license_terms(candidate)

    for item in items:
        raw_lic = ""
        lic_ver = None
        if "license_spdx" in item and item["license_spdx"]:
            raw_lic = str(item["license_spdx"])
        elif isinstance(item.get("extmetadata"), dict):
            meta = item["extmetadata"]
            short = meta.get("LicenseShortName")
            if isinstance(short, dict):
                raw_lic = str(short.get("value", ""))
            elif short is not None:
                raw_lic = str(short)
        elif "license" in item:
            raw_lic = str(item.get("license", ""))
            lic_ver = str(item.get("license_version", "")) if item.get("license_version") else None
        elif "License" in item:
            raw_lic = str(item.get("License", ""))
        elif "track.license" in item:
            raw_lic = str(item.get("track.license", ""))

        spdx = normalize_license_spdx(raw_lic, lic_ver)
        has_blocked_tok = _matches_blocked(raw_lic) or _matches_blocked(spdx)
        if spdx in allow and not has_blocked_tok:
            enriched = dict(item)
            enriched["normalized_spdx"] = spdx
            accepted.append(enriched)
        else:
            q = dict(item)
            q["normalized_spdx"] = spdx
            q["quarantine_reason"] = f"License '{spdx}' (raw '{raw_lic}') not in strict allowlist"
            quarantined.append(q)

    return accepted, quarantined


def _add_failure(failures: list[dict[str, str]], entry_id: str, code: str, message: str) -> None:
    failures.append({"id": entry_id, "code": code, "message": message})


def _validate_manifest_schema(raw: Any, schema: dict[str, Any]) -> list[str]:
    """Strict structural validator honoring configs/source_manifest.schema.json."""
    errors: list[str] = []
    try:
        import jsonschema  # type: ignore

        try:
            jsonschema.validate(instance=raw, schema=schema)
        except jsonschema.ValidationError as exc:
            errors.append(f"jsonschema: {exc.message}")
    except ImportError:
        pass

    if not isinstance(raw, dict):
        return errors + ["Manifest root must be a JSON object with 'schema_version' and 'entries'."]
    if raw.get("schema_version") != "1.0":
        errors.append("Manifest 'schema_version' must equal '1.0'.")
    entries = raw.get("entries")
    if not isinstance(entries, list) or len(entries) < 1:
        errors.append("Manifest 'entries' must be a non-empty list.")
    return errors


def _load_receipts(receipt_path: Path) -> dict[str, dict[str, Any]]:
    if not receipt_path.is_file():
        return {}
    try:
        raw = json.loads(receipt_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    if isinstance(raw, dict):
        if isinstance(raw.get("receipts"), dict):
            return {str(k): v for k, v in raw["receipts"].items() if isinstance(v, dict)}
        if isinstance(raw.get("receipts"), list):
            return {
                str(item["id"]): item
                for item in raw["receipts"]
                if isinstance(item, dict) and "id" in item
            }
    return {}


def verify_manifest(
    manifest_path: Path | str,
    schema_path: Path | str = "configs/source_manifest.schema.json",
    blocked_path: Path | str = "sources/blocked_patterns.json",
    receipt_path: Path | str = "sources/ingest_receipt.json",
    offline: bool = False,
    online_check: bool = False,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Validate manifest entries against legal, schema, receipt, and SHA-256 rules."""
    root = Path(repo_root).resolve() if repo_root is not None else find_repo_root()

    def _resolve(p: Path | str) -> Path:
        cand = Path(p)
        return cand if cand.is_absolute() else (root / cand)

    m_path = _resolve(manifest_path)
    s_path = _resolve(schema_path)
    b_path = _resolve(blocked_path)
    r_path = _resolve(receipt_path)

    effective_offline = bool(offline or os.environ.get("OFFLINE_MODE") == "1")
    failures: list[dict[str, str]] = []
    passed_ids: list[str] = []

    if not m_path.is_file():
        _add_failure(failures, "__manifest__", "MISSING_MANIFEST", f"Manifest not found: {m_path}")
        return {"ok": False, "checked_count": 0, "passed_ids": [], "failures": failures, "offline": effective_offline}

    try:
        manifest_raw = json.loads(m_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        _add_failure(failures, "__manifest__", "INVALID_JSON", f"Invalid JSON in manifest: {exc}")
        return {"ok": False, "checked_count": 0, "passed_ids": [], "failures": failures, "offline": effective_offline}

    schema = json.loads(s_path.read_text(encoding="utf-8")) if s_path.is_file() else {}
    blocked = json.loads(b_path.read_text(encoding="utf-8")) if b_path.is_file() else {}

    domain_allowlist = set(schema.get("x_domain_allowlist", DEFAULT_DOMAIN_ALLOWLIST))
    blocked_substrings = [s.lower() for s in blocked.get("blocked_url_substrings", [])]
    blocked_schemes = {s.lower() for s in blocked.get("blocked_schemes", ["http", "ftp", "mock", "local", "file", "data"])}
    blocked_lic_tokens = [s.upper() for s in blocked.get("blocked_license_tokens", [])]
    blocked_datasets = blocked.get("blocked_datasets", [])

    schema_errors = _validate_manifest_schema(manifest_raw, schema)
    if schema_errors:
        for msg in schema_errors:
            _add_failure(failures, "__manifest__", "SCHEMA_ERROR", msg)
        if not isinstance(manifest_raw, dict) or not isinstance(manifest_raw.get("entries"), list):
            return {"ok": False, "checked_count": 0, "passed_ids": [], "failures": failures, "offline": effective_offline}

    entries = manifest_raw.get("entries", [])
    receipts = _load_receipts(r_path)
    seen_ids: set[str] = set()

    required_fields = (
        "id",
        "kind",
        "modality",
        "canonical_url",
        "license_spdx",
        "per_item_license_rule",
        "attribution_text",
        "retrieved_at_utc",
        "local_cache_path",
        "usage_scope",
    )

    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            _add_failure(failures, f"entry_{idx}", "SCHEMA_ERROR", "Entry must be a JSON object.")
            continue

        eid = str(entry.get("id", f"entry_{idx}"))
        entry_failed = False

        def fail(code: str, message: str) -> None:
            nonlocal entry_failed
            entry_failed = True
            _add_failure(failures, eid, code, message)

        # Required fields & uniqueness
        for req in required_fields:
            if req not in entry:
                fail("SCHEMA_ERROR", f"Missing required field '{req}'.")

        if not _ID_RE.match(eid):
            fail("SCHEMA_ERROR", f"Invalid id '{eid}' (must match ^[a-z0-9_]{{3,64}}$).")
        if eid in seen_ids:
            fail("DUPLICATE_ID", f"Duplicate manifest entry id '{eid}'.")
        seen_ids.add(eid)

        kind = str(entry.get("kind", ""))
        modality = str(entry.get("modality", ""))
        rule = str(entry.get("per_item_license_rule", ""))
        scope = str(entry.get("usage_scope", ""))
        if kind not in VALID_KINDS:
            fail("SCHEMA_ERROR", f"Invalid kind '{kind}'.")
        if modality not in VALID_MODALITIES:
            fail("SCHEMA_ERROR", f"Invalid modality '{modality}'.")
        if rule not in VALID_RULES:
            fail("SCHEMA_ERROR", f"Invalid per_item_license_rule '{rule}'.")
        if scope not in VALID_SCOPES:
            fail("SCHEMA_ERROR", f"Invalid usage_scope '{scope}'.")
        if kind == "reference_repo" and scope != "architecture_study_only":
            fail("SCHEMA_ERROR", "reference_repo entries must have usage_scope='architecture_study_only'.")

        retrieved_at = str(entry.get("retrieved_at_utc", ""))
        if not _UTC_RE.match(retrieved_at):
            fail("SCHEMA_ERROR", f"Invalid retrieved_at_utc '{retrieved_at}'.")

        # URL scheme, fake/placeholder substrings, and domain allowlist
        url = str(entry.get("canonical_url", ""))
        parsed = urllib.parse.urlparse(url)
        scheme = parsed.scheme.lower()
        hostname = (parsed.hostname or "").lower()
        if scheme in blocked_schemes or scheme != "https":
            fail("BLOCKED_URL_PATTERN", f"URL '{url}' uses disallowed scheme '{scheme}' (must be https).")

        haystack = " ".join(
            [
                url.lower(),
                eid.lower(),
                str(entry.get("local_cache_path", "")).lower(),
                str(entry.get("attribution_text", "")).lower(),
            ]
        )
        for bad_sub in blocked_substrings:
            if bad_sub in haystack:
                fail("BLOCKED_URL_PATTERN", f"Blocked placeholder/fake substring '{bad_sub}' matched in entry.")
                break

        if hostname not in domain_allowlist:
            fail("DISALLOWED_DOMAIN", f"Hostname '{hostname}' is not in the domain allowlist.")

        # Blocked trap datasets
        ds_haystack = f"{eid.lower()} {url.lower()} {str(entry.get('attribution_text', '')).lower()}"
        for trap in blocked_datasets:
            kw = str(trap.get("id_or_keyword", "")).lower()
            if kw and kw in ds_haystack:
                fail("BLOCKED_DATASET", f"Matched blocked dataset '{kw}': {trap.get('reason', '')}")

        # License allowlist & blocked license tokens
        spdx = str(entry.get("license_spdx", ""))
        spdx_parts = set(re.split(r"[^A-Z0-9]+", spdx.upper()))
        for tok in blocked_lic_tokens:
            if (len(tok) <= 4 and tok in spdx_parts) or (len(tok) > 4 and tok in spdx.upper()):
                fail("DISALLOWED_LICENSE", f"License '{spdx}' matches blocked token '{tok}'.")
                break
        if spdx not in ALLOWED_SPDX:
            fail("DISALLOWED_LICENSE", f"License '{spdx}' is not in strict SPDX allowlist.")

        # Attribution rule
        attrib = str(entry.get("attribution_text", "")).strip()
        if spdx not in ("CC0-1.0", "PDM-1.0") and len(attrib) < 8:
            fail("MISSING_ATTRIBUTION", f"License '{spdx}' requires non-empty attribution_text (>= 8 chars).")

        # Path safety & cryptographic provenance
        rel_cache = str(entry.get("local_cache_path", ""))
        cache_path_obj = Path(rel_cache)
        if cache_path_obj.is_absolute() or ".." in cache_path_obj.parts:
            fail("UNSAFE_PATH", f"Unsafe local_cache_path '{rel_cache}'.")
        else:
            resolved_cache = (root / cache_path_obj).resolve()
            try:
                resolved_cache.relative_to(root)
            except ValueError:
                fail("UNSAFE_PATH", f"local_cache_path '{rel_cache}' escapes repository root.")
                resolved_cache = None

            if kind == "reference_repo":
                commit_sha = str(entry.get("commit_sha", ""))
                if not _SHA1_RE.match(commit_sha):
                    fail("SCHEMA_ERROR", f"reference_repo requires 40-char lowercase commit_sha, got '{commit_sha}'.")
                if not rel_cache.strip():
                    fail("MISSING_CACHED_FILE", "reference_repo local_cache_path must be non-empty.")
                elif resolved_cache is not None and not resolved_cache.is_file():
                    fail("MISSING_CACHED_FILE", f"Reference cache file missing: {rel_cache}")
            else:
                norm_rel = rel_cache.replace("\\", "/")
                if not norm_rel.startswith("data/verified_raw/"):
                    fail("UNSAFE_PATH", f"Dataset local_cache_path must start with 'data/verified_raw/', got '{rel_cache}'.")
                sha_decl = str(entry.get("sha256", ""))
                if not _SHA256_RE.match(sha_decl):
                    fail("SCHEMA_ERROR", f"Dataset entry requires 64-char lowercase sha256, got '{sha_decl}'.")
                if resolved_cache is not None:
                    if not resolved_cache.is_file() or resolved_cache.stat().st_size <= 0:
                        fail("MISSING_CACHED_FILE", f"Cached raw dataset file missing or empty: {rel_cache}")
                    else:
                        actual_sha = sha256_file(resolved_cache)
                        if actual_sha != sha_decl:
                            fail("SHA256_MISMATCH", f"SHA-256 mismatch for '{rel_cache}': expected {sha_decl}, got {actual_sha}")

                rec = receipts.get(eid)
                if rec is None:
                    fail("MISSING_RECEIPT", f"No ingest receipt found for '{eid}' in {r_path}.")
                else:
                    if rec.get("canonical_url") != url:
                        fail("RECEIPT_MISMATCH", f"Receipt canonical_url mismatch for '{eid}'.")
                    if int(rec.get("http_status", 0)) != 200:
                        fail("RECEIPT_MISMATCH", f"Receipt http_status is not 200 for '{eid}'.")
                    if not (rec.get("etag") or rec.get("last_modified")):
                        fail("RECEIPT_MISMATCH", f"Receipt missing etag and last_modified for '{eid}'.")
                    if not _UTC_RE.match(str(rec.get("retrieved_at_utc", ""))):
                        fail("RECEIPT_MISMATCH", f"Receipt missing valid retrieved_at_utc for '{eid}'.")
                    if rec.get("sha256") != sha_decl:
                        fail("RECEIPT_MISMATCH", f"Receipt sha256 mismatch for '{eid}'.")

                if online_check and not effective_offline:
                    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "LightweightMultimodalStudio/1.0"})
                    try:
                        with urllib.request.urlopen(req, timeout=10) as resp:
                            if getattr(resp, "status", 200) >= 400:
                                fail("ONLINE_CHECK_FAILED", f"HEAD {url} returned HTTP {resp.status}")
                    except Exception as exc:
                        fail("ONLINE_CHECK_FAILED", f"HEAD {url} failed: {exc}")

        if not entry_failed:
            passed_ids.append(eid)

    return {
        "ok": len(failures) == 0,
        "checked_count": len(entries),
        "passed_ids": passed_ids,
        "failures": failures,
        "offline": effective_offline,
    }
