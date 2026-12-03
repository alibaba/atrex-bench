"""Unified resolution for V2 (Operator + Collection) and legacy V1 operator bundles."""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

DatasetLayout = Literal["v2", "v1"]


@dataclass(frozen=True)
class ResolvedReferenceBundle:
    """Resolved file locations for a single operator target in V2 or V1 layout.

    In V2 layout:
      * ``reference_dir`` is ``data/collections/<collection_id>/operators/<operator_id>``
      * ``reference_path`` is ``data/operators/<operator_id>/reference.py``
      * ``input_path`` is ``data/collections/<collection_id>/operators/<operator_id>/input.py``
      * ``shapes_path`` is ``shape_cases.json`` (hidden from generation-stage agents)
      * ``shape_range_path`` is ``shape_range.json`` (visible to generation-stage agents)

    In V1 layout:
      * ``reference_dir`` is ``<operator_dir>``
      * All files live directly inside ``reference_dir`` and ``shapes_path`` is ``shapes.json``.
    """

    layout: DatasetLayout
    operator_id: str
    collection_id: str | None
    reference_dir: Path
    data_root: Path | None
    reference_path: Path
    input_path: Path
    shapes_path: Path
    shape_range_path: Path | None
    metadata_path: Path
    roofline_path: Path
    collection_path: Path | None = None
    solution_path: Path | None = None

    @property
    def is_v2(self) -> bool:
        return self.layout == "v2"

    @property
    def artifact_name(self) -> str:
        """Safe single-segment directory name for eval artifact paths."""
        if self.collection_id:
            return f"{self.collection_id}__{self.operator_id}"
        return self.operator_id or "unknown_kernel"

    @property
    def display_id(self) -> str:
        if self.collection_id:
            return f"{self.collection_id}/{self.operator_id}"
        return self.operator_id

    @property
    def shapes_filename(self) -> str:
        return self.shapes_path.name

    def required_eval_files(self) -> dict[str, Path]:
        """Files required to run evaluation on this target."""
        return {
            "reference.py": self.reference_path,
            "input.py": self.input_path,
            self.shapes_path.name: self.shapes_path,
            "metadata.json": self.metadata_path,
        }

    def agent_visible_files(self) -> dict[str, Path]:
        """Files allowed into a generation-stage agent workspace.

        V2 deliberately withholds ``shape_cases.json``, ``metadata.json``,
        ``roofline.json``, ``collection.json``, and ``solution.py``.
        """
        files: dict[str, Path] = {"reference.py": self.reference_path}
        if self.input_path.is_file():
            files["input.py"] = self.input_path
        if self.is_v2:
            if self.shape_range_path is not None and self.shape_range_path.is_file():
                files["shape_range.json"] = self.shape_range_path
        else:
            if self.shapes_path.is_file():
                files["shapes.json"] = self.shapes_path
        return files


def _validate_single_segment(name: str, field: str) -> str:
    cleaned = name.strip()
    if (
        not cleaned
        or "\x00" in cleaned
        or cleaned in {".", ".."}
        or "/" in cleaned
        or "\\" in cleaned
        or Path(cleaned).name != cleaned
    ):
        raise ValueError(f"{field} must be a single path segment: {name!r}")
    return cleaned


def _reject_symlink(path: Path, root: Path | None = None) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlinked dataset path: {path}")
    if root is not None and path.exists():
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Dataset path escapes root {root}: {path}")


def is_v2_appearance_dir(path: Path) -> bool:
    """Return True if *path* is ``<data_root>/collections/<cid>/operators/<op_id>``."""
    resolved = path.resolve()
    if not resolved.is_dir():
        return False
    parents = resolved.parents
    if len(parents) < 4:
        return False
    if resolved.parent.name != "operators":
        return False
    if parents[2].name != "collections":
        return False
    collection_dir = parents[1]
    if (collection_dir / "collection.json").is_file():
        return True
    # Stripped generation checkout: cleanup_for_generation.py removes
    # collection.json while keeping shape_range.json + operators/<op>/reference.py.
    data_root = parents[3]
    return (resolved / "shape_range.json").is_file() and (
        data_root / "operators" / resolved.name / "reference.py"
    ).is_file()


def _has_v1_operator_dirs(data_root: Path) -> list[Path]:
    if not data_root.is_dir():
        return []
    return sorted(
        entry
        for entry in data_root.iterdir()
        if entry.is_dir()
        and entry.name not in {"operators", "collections"}
        and (entry / "reference.py").is_file()
        and (entry / "shapes.json").is_file()
    )


def detect_dataset_layout(data_root: Path) -> DatasetLayout:
    """Detect whether *data_root* uses V2 (``operators/`` + ``collections/``) or V1 flat dirs.

    Requires a positive V2 marker (populated ``collections/*/collection.json`` or
    ``collections/*/operators/*/shape_cases.json``, or a clean empty V2 skeleton
    with both ``operators/`` and ``collections/`` and no V1-shaped operator dirs)
    so a V1 root containing a stray ``operators/`` subdir is never misclassified.
    """
    collections_dir = data_root / "collections"
    operators_dir = data_root / "operators"
    v1_dirs = _has_v1_operator_dirs(data_root)
    has_populated_v2 = collections_dir.is_dir() and (
        any(collections_dir.glob("*/collection.json"))
        or any(collections_dir.glob("*/operators/*/shape_cases.json"))
    )
    if has_populated_v2:
        if v1_dirs:
            warnings.warn(
                f"Mixed dataset root {data_root} contains both V2 collections and "
                f"{len(v1_dirs)} V1 operator dir(s) ({v1_dirs[0].name}, ...); treating as V2.",
                UserWarning,
                stacklevel=2,
            )
        return "v2"
    if v1_dirs:
        return "v1"
    if operators_dir.is_dir() and collections_dir.is_dir():
        return "v2"
    return "v1"


def resolve_reference_bundle(
    *,
    reference_dir: Path | None = None,
    data_dir: Path | None = None,
    collection: str | None = None,
    operator: str | None = None,
    require_files: bool = True,
) -> ResolvedReferenceBundle:
    """Resolve either a V2 collection appearance or a legacy V1 flat operator directory.

    Supported calling forms:
      1. ``collection="<cid>", operator="<op_id>"[, data_dir=Path("data")]``
      2. ``reference_dir=Path("data/collections/<cid>/operators/<op_id>")``
      3. ``reference_dir=Path("path/to/flat_v1_operator_dir")``
    """
    has_v2_selectors = collection is not None or operator is not None
    if has_v2_selectors and reference_dir is not None:
        raise ValueError("reference_dir cannot be combined with collection/operator selectors")
    if has_v2_selectors:
        if not collection or not operator:
            raise ValueError("Both collection and operator are required when selecting V2 targets")
        collection_name = _validate_single_segment(collection, "collection")
        operator_name = _validate_single_segment(operator, "operator")
        root = (data_dir or Path("data")).resolve()
        collection_dir = root / "collections" / collection_name
        appearance_dir = collection_dir / "operators" / operator_name
        shared_op_dir = root / "operators" / operator_name
        for candidate_dir in (
            root / "collections",
            collection_dir,
            collection_dir / "operators",
            appearance_dir,
            root / "operators",
            shared_op_dir,
        ):
            _reject_symlink(candidate_dir, root)
        if require_files and not collection_dir.is_dir():
            raise FileNotFoundError(f"Collection directory not found: {collection_dir}")
        if require_files and not appearance_dir.is_dir():
            raise FileNotFoundError(f"Collection operator directory not found: {appearance_dir}")
        bundle = ResolvedReferenceBundle(
            layout="v2",
            operator_id=operator_name,
            collection_id=collection_name,
            reference_dir=appearance_dir,
            data_root=root,
            reference_path=shared_op_dir / "reference.py",
            input_path=appearance_dir / "input.py",
            shapes_path=appearance_dir / "shape_cases.json",
            shape_range_path=appearance_dir / "shape_range.json",
            metadata_path=appearance_dir / "metadata.json",
            roofline_path=appearance_dir / "roofline.json",
            collection_path=collection_dir / "collection.json",
            solution_path=(
                appearance_dir / "solution.py"
                if (appearance_dir / "solution.py").is_file()
                else None
            ),
        )
    else:
        if reference_dir is None:
            raise ValueError("Either reference_dir or (collection, operator) must be provided")
        if data_dir is not None:
            raise ValueError(
                "data_dir cannot be combined with reference_dir "
                "(it only applies with collection + operator)"
            )
        resolved = reference_dir.resolve()
        if require_files and not resolved.is_dir():
            raise FileNotFoundError(f"Reference directory not found: {reference_dir}")
        if is_v2_appearance_dir(resolved):
            _reject_symlink(reference_dir)
            collection_dir = resolved.parents[1]
            data_root = resolved.parents[3]
            collection_name = _validate_single_segment(collection_dir.name, "collection")
            operator_name = _validate_single_segment(resolved.name, "operator")
            shared_op_dir = data_root / "operators" / operator_name
            for candidate_dir in (collection_dir, resolved, shared_op_dir):
                _reject_symlink(candidate_dir, data_root)
            bundle = ResolvedReferenceBundle(
                layout="v2",
                operator_id=operator_name,
                collection_id=collection_name,
                reference_dir=resolved,
                data_root=data_root,
                reference_path=shared_op_dir / "reference.py",
                input_path=resolved / "input.py",
                shapes_path=resolved / "shape_cases.json",
                shape_range_path=resolved / "shape_range.json",
                metadata_path=resolved / "metadata.json",
                roofline_path=resolved / "roofline.json",
                collection_path=collection_dir / "collection.json",
                solution_path=(
                    resolved / "solution.py" if (resolved / "solution.py").is_file() else None
                ),
            )
        else:
            bundle = ResolvedReferenceBundle(
                layout="v1",
                operator_id=resolved.name,
                collection_id=None,
                reference_dir=resolved,
                data_root=resolved.parent,
                reference_path=resolved / "reference.py",
                input_path=resolved / "input.py",
                shapes_path=resolved / "shapes.json",
                shape_range_path=None,
                metadata_path=resolved / "metadata.json",
                roofline_path=resolved / "roofline.json",
                collection_path=None,
                solution_path=(
                    resolved / "solution.py" if (resolved / "solution.py").is_file() else None
                ),
            )

    if bundle.is_v2:
        for candidate_file in (
            bundle.reference_path,
            bundle.input_path,
            bundle.shapes_path,
            bundle.shape_range_path,
            bundle.metadata_path,
            bundle.roofline_path,
            bundle.collection_path,
            bundle.solution_path,
        ):
            if candidate_file is not None:
                _reject_symlink(candidate_file, bundle.data_root)

    if require_files:
        for path in bundle.required_eval_files().values():
            if not path.is_file():
                raise FileNotFoundError(f"Required reference file not found: {path}")
        if (
            bundle.is_v2
            and bundle.collection_path is not None
            and not bundle.collection_path.is_file()
        ):
            raise FileNotFoundError(
                f"Required collection manifest not found: {bundle.collection_path}"
            )

    return bundle


def iter_v2_appearances(
    data_root: Path,
    *,
    collection: str | None = None,
    operator: str | None = None,
    require_files: bool = False,
) -> list[ResolvedReferenceBundle]:
    """Enumerate V2 collection operator appearances under *data_root*."""
    resolved_root = data_root.resolve()
    collections_root = resolved_root / "collections"
    if not collections_root.is_dir():
        return []
    if collection is not None:
        collection_dirs = [collections_root / _validate_single_segment(collection, "collection")]
    else:
        collection_dirs = sorted(
            entry
            for entry in collections_root.iterdir()
            if not entry.is_symlink()
            and entry.is_dir()
            and ((entry / "collection.json").is_file() or (entry / "operators").is_dir())
        )
    bundles: list[ResolvedReferenceBundle] = []
    for collection_dir in collection_dirs:
        operators_dir = collection_dir / "operators"
        if collection_dir.is_symlink() or operators_dir.is_symlink() or not operators_dir.is_dir():
            continue
        if operator is not None:
            op_dirs = [operators_dir / _validate_single_segment(operator, "operator")]
        else:
            op_dirs = sorted(
                entry
                for entry in operators_dir.iterdir()
                if not entry.is_symlink() and entry.is_dir()
            )
        for op_dir in op_dirs:
            if op_dir.is_symlink() or not op_dir.is_dir():
                continue
            bundles.append(
                resolve_reference_bundle(
                    data_dir=resolved_root,
                    collection=collection_dir.name,
                    operator=op_dir.name,
                    require_files=require_files,
                )
            )
    return bundles


def resolve_metadata_dtype(
    metadata: Mapping[str, Any],
    *,
    shape_id: str | None = None,
    shape_ids: Iterable[str] | None = None,
) -> str | None:
    """Resolve a primary compute dtype from either V1 or V2 metadata.json.

    When *shape_id* (or a single-element *shape_ids*) is provided, per-case
    ``cases[shape_id].dtype_compute`` takes precedence over top-level ``dtype``.
    When multiple selected cases disagree on ``dtype_compute``, returns
    ``"mixed"`` instead of synthesizing a joined non-dtype label.
    """
    cases = metadata.get("cases")
    if (
        shape_id is not None
        and isinstance(cases, Mapping)
        and isinstance(cases.get(shape_id), Mapping)
    ):
        case_dtype = cases[shape_id].get("dtype_compute")
        if isinstance(case_dtype, str) and case_dtype.strip():
            return case_dtype.strip()
    if shape_ids is not None and isinstance(cases, Mapping):
        selected_dtypes = {
            row["dtype_compute"].strip()
            for sid in shape_ids
            if isinstance((row := cases.get(sid)), Mapping)
            and isinstance(row.get("dtype_compute"), str)
            and row["dtype_compute"].strip()
        }
        if len(selected_dtypes) == 1:
            return next(iter(selected_dtypes))
        if len(selected_dtypes) > 1:
            return "mixed"
    top_dtype = metadata.get("dtype")
    if isinstance(top_dtype, str) and top_dtype.strip():
        return top_dtype.strip()
    if isinstance(cases, Mapping):
        observed = {
            row["dtype_compute"].strip()
            for row in cases.values()
            if isinstance(row, Mapping)
            and isinstance(row.get("dtype_compute"), str)
            and row["dtype_compute"].strip()
        }
        if len(observed) == 1:
            return next(iter(observed))
        if len(observed) > 1 and shape_id is None:
            return "mixed"
    return None


def load_json_mapping(path: Path) -> dict[str, Any]:
    """Load a UTF-8 JSON file and assert its top-level value is a dict."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return raw
