"""CLI for Stage 1: compare eager(reference) against a candidate module."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from atrex_bench.dataset.resolver import resolve_reference_bundle
from atrex_bench.eval.correctness import check_correctness
from atrex_bench.utils import save_json


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check correctness between eager(reference) and a candidate module"
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Path to reference.py or a V2 collection appearance directory",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="V2 collection ID (use together with --operator)",
    )
    parser.add_argument(
        "--operator",
        type=str,
        default=None,
        help="V2 operator ID (use together with --collection)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Dataset root directory for --collection/--operator (default: data)",
    )
    parser.add_argument(
        "--shape-id",
        type=str,
        default="0",
        help="Shape ID from shape_cases.json / shapes.json (default: 0)",
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        required=True,
        help="Path to the candidate Python file",
    )
    parser.add_argument("--atol", type=float, default=1e-2, help="Absolute tolerance")
    parser.add_argument("--rtol", type=float, default=5e-2, help="Relative tolerance")
    parser.add_argument(
        "--num-correctness-cases",
        type=int,
        default=1,
        help="Number of times to sample reference inputs via _make_inputs(**shape.input_kwargs)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Evaluation device: auto, cpu, cuda, cuda:0, hip, hip:0 ...",
    )
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Relative or absolute directory for correctness input checkpoints",
    )
    args = parser.parse_args()
    bundle = None
    if args.collection is not None or args.operator is not None:
        if args.reference is not None:
            parser.error("--reference cannot be combined with --collection/--operator")
        try:
            bundle = resolve_reference_bundle(
                collection=args.collection,
                operator=args.operator,
                data_dir=args.data_dir,
                require_files=True,
            )
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        reference_target = bundle.reference_dir
    elif args.reference is not None:
        if args.data_dir is not None:
            parser.error("--data-dir can only be used together with --collection and --operator")
        reference_target = args.reference
    else:
        parser.error("Either --reference or (--collection and --operator) is required")

    artifact_dir = None
    artifact_root = None
    if args.output is not None:
        artifact_root = args.output.parent
        if args.checkpoint_dir is None:
            artifact_dir = artifact_root / "correctness"
        elif args.checkpoint_dir.is_absolute():
            artifact_dir = args.checkpoint_dir
        else:
            artifact_dir = artifact_root / args.checkpoint_dir

    result = asdict(
        check_correctness(
            reference_path=reference_target,
            candidate_path=args.candidate,
            shape_id=args.shape_id,
            atol=args.atol,
            rtol=args.rtol,
            num_correctness_cases=args.num_correctness_cases,
            device=args.device,
            artifact_dir=artifact_dir,
            artifact_root=artifact_root,
            bundle=bundle,
        )
    )
    if args.output is not None:
        save_json(result, args.output)
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))

    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
