"""Legal provenance verification, clean-room originality auditing, and data preparation."""

from studio.data.check_code_originality import (
    build_reference_signature_from_sources,
    check_code_originality,
    extract_file_units,
)
from studio.data.prepare_data import prepare_dataset
from studio.data.verify_sources import (
    ALLOWED_SPDX,
    DEFAULT_DOMAIN_ALLOWLIST,
    filter_aggregator_items,
    normalize_license_spdx,
    verify_manifest,
)

__all__ = [
    "ALLOWED_SPDX",
    "DEFAULT_DOMAIN_ALLOWLIST",
    "build_reference_signature_from_sources",
    "check_code_originality",
    "extract_file_units",
    "filter_aggregator_items",
    "normalize_license_spdx",
    "prepare_dataset",
    "verify_manifest",
]
