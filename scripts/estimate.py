"""Unified estimator for theoretical compute and implementation-related bytes."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from atrex_bench.dataset.resolver import resolve_reference_bundle
from atrex_bench.eval.estimate import SUPPORTED_ESTIMATE_MODES, estimate
from atrex_bench.utils import save_json


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Estimate roofline-oriented quantities from a contract-compliant module"
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=sorted(SUPPORTED_ESTIMATE_MODES),
        help="Which quantity to estimate.",
    )
    parser.add_argument(
        "--module",
        type=Path,
        default=None,
        help=(
            "Path to the module under evaluation (reference.py, modelnew.py, "
            "or a V2 collection appearance directory)."
        ),
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="V2 collection ID (use together with --operator instead of --module).",
    )
    parser.add_argument(
        "--operator",
        type=str,
        default=None,
        help="V2 operator ID (use together with --collection instead of --module).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Dataset root directory for --collection/--operator (default: data).",
    )
    parser.add_argument(
        "--semantic-source",
        type=Path,
        default=None,
        help=(
            "Optional semantic source module used for W_theoretical or "
            "Q_semantic_lower_bound. Defaults to --module."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Evaluation device: auto, cpu, cuda, cuda:0, hip, hip:0 ...",
    )
    parser.add_argument(
        "--profile-backend",
        type=str,
        default="auto",
        help="Implementation-Q backend: auto or op_trace_estimate.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if the selected mode depends on unsupported or heuristic estimation paths.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Include detailed inputs, op breakdowns, and environment data.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument(
        "--shape-id",
        type=str,
        default="0",
        help=(
            "Which shape from shape_cases.json (V2) or shapes.json (V1) to use. "
            "Defaults to '0'."
        ),
    )
    args = parser.parse_args()

    bundle = None
    if args.collection is not None or args.operator is not None:
        if args.module is not None:
            parser.error("--module cannot be combined with --collection/--operator")
        try:
            bundle = resolve_reference_bundle(
                collection=args.collection,
                operator=args.operator,
                data_dir=args.data_dir,
                require_files=True,
            )
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        module_path = bundle.reference_dir
    elif args.module is not None:
        if args.data_dir is not None:
            parser.error("--data-dir can only be used together with --collection and --operator")
        module_path = args.module
    else:
        parser.error("Either --module or (--collection and --operator) is required")

    result = estimate(
        mode=args.mode,
        module_path=module_path,
        semantic_source_path=args.semantic_source,
        device=args.device,
        profile_backend=args.profile_backend,
        strict=args.strict,
        verbose=args.verbose,
        shape_id=args.shape_id,
        bundle=bundle,
    )
    payload = asdict(result)
    if args.output is not None:
        save_json(payload, args.output)
        print(f"[OUTPUT] {args.output}")
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=False))

    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
