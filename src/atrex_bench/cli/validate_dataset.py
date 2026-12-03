"""CLI for validating an Atrex-Bench V2 (Operator + Collection) dataset."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from atrex_bench.dataset.validation import ValidationError, validate_dataset


def _default_path(repo_root: Path, relative: Path) -> Path:
    candidate = repo_root / relative
    if candidate.exists():
        return candidate
    return relative


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description="Validate an Atrex-Bench V2 dataset root (operators/ + collections/)"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=_default_path(repo_root, Path("data")),
        help="Path to the dataset root directory (default: data)",
    )
    parser.add_argument(
        "--hardware-dir",
        type=Path,
        default=_default_path(repo_root, Path("configs") / "hardware"),
        help="Directory of hardware profile YAML files (default: configs/hardware)",
    )
    parser.add_argument(
        "--skip-hardware-check",
        action="store_true",
        help="Do not require deployment.hardware_profile_id to exist in --hardware-dir",
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Succeed when operators/ and collections/ are both empty (pre-data-release CI)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print validation summary as JSON",
    )
    args = parser.parse_args(argv)

    try:
        summary = validate_dataset(
            args.data_dir,
            hardware_dir=None if args.skip_hardware_check else args.hardware_dir,
            allow_empty=args.allow_empty,
            check_hardware_profiles=not args.skip_hardware_check,
        )
    except ValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(asdict(summary), indent=2))
    else:
        print(
            "OK: "
            f"{summary.operator_count} operator(s), "
            f"{summary.collection_count} collection(s), "
            f"{summary.appearance_count} appearance(s), "
            f"{summary.shape_case_count} shape case(s)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
