"""Atrex-Bench: End-to-end benchmark for kernel generation."""

from atrex_bench.dataset.resolver import (
    ResolvedReferenceBundle,
    resolve_reference_bundle,
)

__version__ = "0.2.0"

__all__ = [
    "ResolvedReferenceBundle",
    "resolve_reference_bundle",
]

# scripts/cleanup_for_generation.py deletes validation, sdk, and shards in
# stripped generation checkouts so agents cannot access evaluation tooling;
# guard only those first-party modules while letting missing dependencies fail.
try:
    from atrex_bench.dataset.validation import (
        ValidationError as ValidationError,
    )
    from atrex_bench.dataset.validation import (
        ValidationSummary as ValidationSummary,
    )
    from atrex_bench.dataset.validation import (
        validate_dataset as validate_dataset,
    )
except ModuleNotFoundError as _exc:
    if _exc.name != "atrex_bench.dataset.validation":
        raise
else:
    __all__.extend(["ValidationError", "ValidationSummary", "validate_dataset"])

try:
    from atrex_bench.sdk import (
        AtrexConfigError as AtrexConfigError,
    )
    from atrex_bench.sdk import (
        AtrexEvaluationError as AtrexEvaluationError,
    )
    from atrex_bench.sdk import (
        AtrexSDKError as AtrexSDKError,
    )
    from atrex_bench.sdk import (
        evaluate as evaluate,
    )
except ModuleNotFoundError as _exc:
    if _exc.name != "atrex_bench.sdk":
        raise
else:
    __all__.extend(["AtrexConfigError", "AtrexEvaluationError", "AtrexSDKError", "evaluate"])

try:
    from atrex_bench.shards import (
        SHAPE_SHARD_SCHEMA_VERSION as SHAPE_SHARD_SCHEMA_VERSION,
    )
    from atrex_bench.shards import (
        merge_evaluation_shards as merge_evaluation_shards,
    )
except ModuleNotFoundError as _exc:
    if _exc.name != "atrex_bench.shards":
        raise
else:
    __all__.extend(["SHAPE_SHARD_SCHEMA_VERSION", "merge_evaluation_shards"])
