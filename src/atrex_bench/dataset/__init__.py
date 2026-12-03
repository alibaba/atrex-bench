"""Dataset layout resolution, canonical hashing, and V2 validation."""

from atrex_bench.dataset.resolver import (
    ResolvedReferenceBundle,
    detect_dataset_layout,
    is_v2_appearance_dir,
    iter_v2_appearances,
    resolve_metadata_dtype,
    resolve_reference_bundle,
)

__all__ = [
    "ResolvedReferenceBundle",
    "detect_dataset_layout",
    "is_v2_appearance_dir",
    "iter_v2_appearances",
    "resolve_metadata_dtype",
    "resolve_reference_bundle",
]

try:
    from atrex_bench.dataset.validation import (
        COLLECTION_ID_RE as COLLECTION_ID_RE,
    )
    from atrex_bench.dataset.validation import (
        OPERATOR_ID_RE as OPERATOR_ID_RE,
    )
    from atrex_bench.dataset.validation import (
        ValidationError as ValidationError,
    )
    from atrex_bench.dataset.validation import (
        ValidationSummary as ValidationSummary,
    )
    from atrex_bench.dataset.validation import (
        canonical_json as canonical_json,
    )
    from atrex_bench.dataset.validation import (
        canonical_sha256 as canonical_sha256,
    )
    from atrex_bench.dataset.validation import (
        collection_content_id as collection_content_id,
    )
    from atrex_bench.dataset.validation import (
        validate_dataset as validate_dataset,
    )
except ModuleNotFoundError as _exc:
    if _exc.name not in {"atrex_bench.dataset.validation", "yaml"}:
        raise
else:
    __all__.extend(
        [
            "COLLECTION_ID_RE",
            "OPERATOR_ID_RE",
            "ValidationError",
            "ValidationSummary",
            "canonical_json",
            "canonical_sha256",
            "collection_content_id",
            "validate_dataset",
        ]
    )
