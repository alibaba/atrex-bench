"""Whole-dataset validation for the Atrex-Bench V2 (Operator + Collection) schema."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import yaml

OPERATOR_ID_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")
COLLECTION_ID_RE = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)+$")
_LEGACY_CONTENT_DIR_RE = re.compile(r"^collection-[0-9a-f]{12}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_TOP_LEVEL_ALLOWED = {"operators", "collections", "README.md", ".gitkeep"}
_OPERATOR_REQUIRED_FILES = {"reference.py"}
_OPERATOR_ALLOWED_FILES = {"reference.py", "input.py"}
_COLLECTION_REQUIRED = {"collection.json", "operators"}
_COLLECTION_ALLOWED = {"collection.json", "operators", "README.md"}
_APPEARANCE_REQUIRED_JSON = {
    "metadata.json",
    "roofline.json",
    "shape_cases.json",
    "shape_range.json",
}
_APPEARANCE_ALLOWED_FILES = _APPEARANCE_REQUIRED_JSON | {"input.py", "solution.py"}

_ALLOWED_INVARIANT_NODES = {
    ast.Expression,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.UnaryOp,
    ast.Not,
    ast.USub,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.FloorDiv,
    ast.Mod,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Call,
    ast.Subscript,
}
_INVARIANT_FUNCTIONS = {
    "len": len,
    "max": max,
    "min": min,
    "sum": sum,
    "set": set,
    "sorted": sorted,
}
_ALLOWED_METADATA_FIELDS = {
    "schema_version",
    "display_name",
    "description",
    "operator_family",
    "tags",
    "dtype",
    "input_dtypes",
    "output_dtypes",
    "origin",
    "benchmark_contract",
    "validation",
    "cases",
    "workload_provenance",
    "real_input_receipt",
    "real_inputs",
    "scoring",
    "data_quality",
    "code",
    "roofline_cost_model",
    "roofline_cost_model_evidence",
}


class ValidationError(ValueError):
    """A stable, structured dataset validation failure."""

    def __init__(self, code: str, path: Path, message: str) -> None:
        self.code = code
        self.path = path
        self.message = message
        super().__init__(f"{code}: {path}: {message}")


@dataclass(frozen=True)
class ValidationSummary:
    operator_count: int
    collection_count: int
    appearance_count: int
    shape_case_count: int


def canonical_json(value: object) -> bytes:
    """Serialize *value* to canonical UTF-8 JSON bytes."""
    try:
        return json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"value is not canonical JSON: {exc}") from exc


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def collection_content_id(manifest: object) -> str:
    return "collection-" + canonical_sha256(manifest)[:12]


def _fail(code: str, path: Path, message: str) -> None:
    raise ValidationError(code, path, message)


def _reject_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant {value!r}")


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"non-finite JSON number {value!r}")
    return parsed


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_pairs,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except UnicodeError as exc:
        _fail("invalid_json", path, f"file is not valid UTF-8: {exc}")
    except OSError as exc:
        _fail("invalid_json", path, f"cannot read file: {exc}")
    except (json.JSONDecodeError, ValueError) as exc:
        _fail("invalid_json", path, str(exc))
    if not isinstance(value, dict):
        _fail("invalid_json", path, "top-level value must be an object")
    return value


def _require_keys(
    value: Mapping[str, Any], required: set[str], path: Path, *, exact: bool = False
) -> None:
    missing = required - set(value)
    if missing:
        _fail("missing_field", path, f"missing fields: {sorted(missing)}")
    if exact:
        extra = set(value) - required
        if extra:
            _fail("unexpected_field", path, f"unexpected fields: {sorted(extra)}")


_IGNORED_RUNTIME_ENTRIES = frozenset({"__pycache__", ".DS_Store"})


def _safe_entries(path: Path) -> list[Path]:
    if path.is_symlink():
        _fail("unsafe_path", path, "symlinks are forbidden")
    try:
        entries = sorted(path.iterdir())
    except OSError as exc:
        _fail("unsafe_path", path, f"cannot list directory: {exc}")
    if any(entry.is_symlink() for entry in entries):
        _fail("unsafe_path", path, "symlinks are forbidden")
    return [
        entry
        for entry in entries
        if entry.name not in _IGNORED_RUNTIME_ENTRIES and entry.suffix not in {".pyc", ".pyo"}
    ]


def _reject_private_values(
    value: object,
    path: Path,
    field: str = "",
    *,
    allow_public_https: bool = False,
) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_str = str(key)
            next_allow = allow_public_https or (field == "input_artifact" and key_str == "url")
            _reject_private_values(child, path, key_str, allow_public_https=next_allow)
    elif isinstance(value, list):
        for child in value:
            _reject_private_values(child, path, field, allow_public_https=allow_public_https)
    elif isinstance(value, str):
        if allow_public_https and value.startswith("https://") and ".." not in value.split("/"):
            return
        path_parts = value.replace("\\", "/").split("/")
        looks_private = (
            value.startswith(("/", "~/"))
            or "://" in value
            or ".." in path_parts
            or re.match(r"^[A-Za-z]:[\\/]", value) is not None
        )
        if looks_private:
            _fail(
                "release_path_leak",
                path,
                f"{field} contains a private path or endpoint",
            )


def _python_tree(path: Path) -> ast.Module:
    try:
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, UnicodeError, SyntaxError) as exc:
        _fail("invalid_operator_source", path, str(exc))


def _function(tree: ast.Module, name: str, *, class_name: str | None = None) -> ast.FunctionDef:
    body: list[ast.stmt] = tree.body
    if class_name is not None:
        classes = [
            node for node in body if isinstance(node, ast.ClassDef) and node.name == class_name
        ]
        if len(classes) != 1:
            raise LookupError(f"requires exactly one class {class_name}")
        body = classes[0].body
    functions = [node for node in body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(functions) != 1:
        raise LookupError(f"requires exactly one function {name}")
    return functions[0]


def _parameters(function: ast.FunctionDef, *, drop_self: bool = False) -> tuple[set[str], set[str]]:
    positional = list(function.args.posonlyargs) + list(function.args.args)
    names = [argument.arg for argument in positional]
    if drop_self and names and names[0] == "self":
        names.pop(0)
        positional.pop(0)
    default_count = len(function.args.defaults)
    required = set(names[: len(names) - default_count] if default_count else names)
    for argument, default in zip(function.args.kwonlyargs, function.args.kw_defaults):
        names.append(argument.arg)
        if default is None:
            required.add(argument.arg)
    return set(names), required


def _returned_dict_keys(function: ast.FunctionDef) -> set[str] | None:
    returns = [node for node in ast.walk(function) if isinstance(node, ast.Return)]
    if len(returns) != 1 or not isinstance(returns[0].value, ast.Dict):
        return None
    keys: set[str] = set()
    for key in returns[0].value.keys:
        if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
            return None
        keys.add(key.value)
    return keys


def _root_name(value: ast.AST) -> str | None:
    while isinstance(value, (ast.Attribute, ast.Subscript)):
        value = value.value
    return value.id if isinstance(value, ast.Name) else None


def _mutated_parameters(function: ast.FunctionDef) -> set[str]:
    mutated: set[str] = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr.endswith("_"):
                name = _root_name(node.func.value)
                if name:
                    mutated.add(name)
        elif isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, (ast.Subscript, ast.Attribute)):
                    name = _root_name(target)
                    if name:
                        mutated.add(name)
    return mutated


def _operator_contract(
    operator_dir: Path,
    *,
    input_path: Path,
    cache: dict[tuple[Path, Path], dict[str, Any]],
) -> dict[str, Any]:
    reference_path = operator_dir / "reference.py"
    key = (reference_path.resolve(), input_path.resolve())
    if key in cache:
        return cache[key]
    input_tree = _python_tree(input_path)
    reference_tree = _python_tree(reference_path)
    try:
        make_inputs = _function(input_tree, "_make_inputs")
        forward = _function(reference_tree, "forward", class_name="Model")
    except LookupError as exc:
        _fail("invalid_operator_source", operator_dir, str(exc))
    input_parameters, required_inputs = _parameters(make_inputs)
    forward_parameters, _ = _parameters(forward, drop_self=True)
    try:
        constructor = _function(reference_tree, "__init__", class_name="Model")
    except LookupError:
        init_parameters: set[str] = set()
        required_init: set[str] = set()
    else:
        init_parameters, required_init = _parameters(constructor, drop_self=True)
    returned = _returned_dict_keys(make_inputs)
    if returned is not None and returned != forward_parameters:
        _fail(
            "abi_incompatible_false_sharing",
            operator_dir,
            "input.py returned keys do not match Model.forward parameters: "
            f"{sorted(returned)} != {sorted(forward_parameters)}",
        )
    contract = {
        "input_parameters": input_parameters,
        "required_inputs": required_inputs,
        "init_parameters": init_parameters,
        "required_init": required_init,
        "forward_parameters": forward_parameters,
        "mutated_parameters": _mutated_parameters(forward) & forward_parameters,
    }
    cache[key] = contract
    return contract


def _normalize_hw_id(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")


def _load_hardware_profile_ids(hardware_dir: Path) -> set[str]:
    if not hardware_dir.is_dir():
        return set()
    ids: set[str] = set()
    for yaml_path in sorted(hardware_dir.glob("*.yaml")):
        ids.add(_normalize_hw_id(yaml_path.stem))
        try:
            raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(raw, Mapping):
            hw = raw.get("hardware")
            if isinstance(hw, Mapping) and isinstance(hw.get("name"), str) and hw["name"].strip():
                ids.add(_normalize_hw_id(hw["name"]))
    return ids


def _validate_collection(
    path: Path,
    value: Mapping[str, Any],
    *,
    known_hardware_ids: set[str] | None = None,
) -> None:
    _require_keys(
        value,
        {"schema_version", "stage", "coverage", "traffic", "deployment", "source"}
        | ({"quality"} if "quality" in value else set()),
        path,
        exact=True,
    )
    if value["schema_version"] != "atrex.collection.v2":
        _fail(
            "invalid_collection", path, "unsupported schema_version (expected atrex.collection.v2)"
        )
    if value["stage"] not in {"prefill", "decode", "hybrid"}:
        _fail("invalid_collection", path, "invalid stage")
    for field in ("coverage", "traffic", "deployment", "source"):
        if not isinstance(value[field], Mapping):
            _fail("invalid_collection", path, f"{field} must be an object")
    if "quality" in value and not isinstance(value["quality"], Mapping):
        _fail("invalid_collection", path, "quality must be an object")

    coverage = value["coverage"]
    if set(coverage) != {"scope", "excluded_families"}:
        _fail("invalid_collection", path, "coverage must contain scope/excluded_families")
    if not isinstance(coverage["scope"], str) or not coverage["scope"].strip():
        _fail("invalid_collection", path, "coverage.scope must be non-empty")
    excluded = coverage["excluded_families"]
    if not isinstance(excluded, list) or not all(
        isinstance(item, str) and item for item in excluded
    ):
        _fail("invalid_collection", path, "coverage.excluded_families must be non-empty strings")

    traffic = value["traffic"]
    traffic_allowed = {
        "kind",
        "request_concurrency",
        "request_input_tokens",
        "request_output_tokens",
        "cache_state",
    }
    if not {"kind", "request_concurrency"} <= set(traffic) or set(traffic) - traffic_allowed:
        _fail("invalid_collection", path, "traffic has missing or unexpected fields")
    if not isinstance(traffic["kind"], str) or not traffic["kind"].strip():
        _fail("invalid_collection", path, "traffic.kind must be non-empty")
    if type(traffic["request_concurrency"]) is not int or traffic["request_concurrency"] <= 0:
        _fail("invalid_collection", path, "request_concurrency must be a positive integer")
    for int_field in ("request_input_tokens", "request_output_tokens"):
        if int_field in traffic and (
            type(traffic[int_field]) is not int or traffic[int_field] <= 0
        ):
            _fail("invalid_collection", path, f"traffic.{int_field} must be a positive integer")
    if "cache_state" in traffic and (
        not isinstance(traffic["cache_state"], str) or not traffic["cache_state"].strip()
    ):
        _fail("invalid_collection", path, "traffic.cache_state must be a non-empty string")

    deployment = value["deployment"]
    _require_keys(
        deployment,
        {
            "hardware_profile_id",
            "accelerator_count",
            "serving_mode",
            "parallelism",
            "model",
            "runtime",
            "engine",
        },
        path,
        exact=True,
    )
    parallelism = deployment["parallelism"]
    if not isinstance(parallelism, Mapping) or set(parallelism) != {"tp", "dp", "ep"}:
        _fail("invalid_collection", path, "parallelism must contain tp/dp/ep")
    if not all(type(item) is int and item > 0 for item in parallelism.values()):
        _fail("invalid_collection", path, "parallelism sizes must be positive integers")
    model = deployment["model"]
    if not isinstance(model, Mapping) or set(model) != {
        "id",
        "revision",
        "runtime_dtype",
        "weight_quantization",
    }:
        _fail("invalid_collection", path, "model identity is incomplete")
    runtime = deployment["runtime"]
    if (
        not isinstance(runtime, Mapping)
        or not {"framework", "version"} <= set(runtime)
        or (set(runtime) - {"framework", "version", "commit"})
    ):
        _fail("invalid_collection", path, "runtime identity is incomplete")
    if not isinstance(deployment["engine"], Mapping):
        _fail("invalid_collection", path, "deployment.engine must be an object")
    scalar_identity = {
        "hardware_profile_id": deployment["hardware_profile_id"],
        "serving_mode": deployment["serving_mode"],
        **model,
        **runtime,
    }
    if not all(isinstance(item, str) and item.strip() for item in scalar_identity.values()):
        _fail("invalid_collection", path, "deployment identity fields must be non-empty strings")
    if type(deployment["accelerator_count"]) is not int or deployment["accelerator_count"] <= 0:
        _fail("invalid_collection", path, "accelerator_count must be a positive integer")
    if known_hardware_ids is not None:
        hw_norm = _normalize_hw_id(deployment["hardware_profile_id"])
        if hw_norm not in known_hardware_ids:
            _fail(
                "unknown_hardware_profile",
                path,
                (
                    f"hardware_profile_id {deployment['hardware_profile_id']!r} "
                    "not found in configs/hardware/"
                ),
            )

    source = value["source"]
    source_allowed = {"kind", "manifest_sha256", "shape_observation", "deployment_snapshot"}
    if "kind" not in source or set(source) - source_allowed:
        _fail("invalid_collection", path, "source has missing or unexpected fields")
    if not isinstance(source["kind"], str) or not source["kind"].strip():
        _fail("invalid_collection", path, "source.kind must be a non-empty string")
    if "manifest_sha256" in source and not _SHA256_RE.fullmatch(str(source["manifest_sha256"])):
        _fail("invalid_collection", path, "source.manifest_sha256 is invalid")


def _validate_invariant(expression: str, context: Mapping[str, Any], path: Path) -> None:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        _fail("invalid_shape_invariant", path, str(exc))
    for node in ast.walk(tree):
        if type(node) not in _ALLOWED_INVARIANT_NODES:
            _fail("invalid_shape_invariant", path, f"forbidden node {type(node).__name__}")
        if isinstance(node, ast.Call) and (
            not isinstance(node.func, ast.Name) or node.func.id not in _INVARIANT_FUNCTIONS
        ):
            _fail("invalid_shape_invariant", path, "forbidden call")
        if isinstance(node, ast.Subscript) and not isinstance(node.slice, ast.Constant):
            _fail("invalid_shape_invariant", path, "subscript must use a constant")
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    unknown = names - set(context) - set(_INVARIANT_FUNCTIONS)
    if unknown:
        _fail("invalid_shape_invariant", path, f"unknown names: {sorted(unknown)}")
    try:
        result = eval(  # noqa: S307 - AST nodes and globals are strictly restricted above.
            compile(tree, str(path), "eval"),
            {"__builtins__": {}},
            {**_INVARIANT_FUNCTIONS, **context},
        )
    except Exception as exc:
        _fail("invalid_shape_invariant", path, f"evaluation failed: {exc}")
    if result is not True:
        _fail("invalid_shape_invariant", path, f"invariant is not true: {expression}")


def _matches(value: object, spec: object, path: Path) -> bool:
    if not isinstance(spec, Mapping):
        return value == spec
    if "type" not in spec and "one_of" not in spec:
        return (
            isinstance(value, Mapping)
            and set(value) == set(spec)
            and all(_matches(value[key], child, path) for key, child in spec.items())
        )
    if "one_of" in spec:
        choices = spec["one_of"]
        return isinstance(choices, list) and any(
            _matches(value, choice, path) for choice in choices
        )
    kind = spec.get("type")
    if kind == "null":
        return value is None
    if kind == "integer":
        if type(value) is not int:
            return False
        if "min" in spec and value < spec["min"]:
            return False
        if "max" in spec and value > spec["max"]:
            return False
        return "values" not in spec or value in spec["values"]
    if kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if "min" in spec and value < spec["min"]:
            return False
        if "max" in spec and value > spec["max"]:
            return False
        return "values" not in spec or value in spec["values"]
    if kind == "boolean":
        return isinstance(value, bool) and ("values" not in spec or value in spec["values"])
    if kind == "string":
        return isinstance(value, str) and ("values" not in spec or value in spec["values"])
    if kind == "array":
        if not isinstance(value, list):
            return False
        length_spec = spec.get("length")
        if isinstance(length_spec, int):
            if len(value) != length_spec:
                return False
        elif isinstance(length_spec, Mapping):
            if "min" in length_spec and len(value) < length_spec["min"]:
                return False
            if "max" in length_spec and len(value) > length_spec["max"]:
                return False
        if "min_length" in spec and len(value) < spec["min_length"]:
            return False
        if "max_length" in spec and len(value) > spec["max_length"]:
            return False
        if "positions" in spec:
            positions = spec["positions"]
            if not isinstance(positions, list) or len(positions) != len(value):
                return False
            return all(_matches(item, pos_spec, path) for item, pos_spec in zip(value, positions))
        return all(_matches(item, spec.get("items", item), path) for item in value)
    if kind == "object":
        properties = spec.get("properties")
        if not isinstance(properties, Mapping):
            return False
        required = spec.get("required", list(properties))
        return (
            isinstance(value, Mapping)
            and isinstance(required, list)
            and all(isinstance(key, str) for key in required)
            and set(required) <= set(value) <= set(properties)
            and set(required) <= set(properties)
            and all(_matches(child, properties[key], path) for key, child in value.items())
        )
    _fail("invalid_shape_range", path, f"unsupported range type {kind!r}")


def _validate_shape_range(
    shape_id: str,
    case: Mapping[str, Any],
    shape_range: Mapping[str, Any],
    path: Path,
) -> None:
    _require_keys(
        shape_range, {"init_kwargs", "input_kwargs", "cross_field_invariants"}, path, exact=True
    )
    _require_keys(case, {"init_kwargs", "input_kwargs"}, path, exact=True)
    init = case["init_kwargs"]
    inputs = case["input_kwargs"]
    if init is not None and not isinstance(init, Mapping):
        _fail("invalid_shape_case", path, f"{shape_id}.init_kwargs must be object or null")
    if not isinstance(inputs, Mapping):
        _fail("invalid_shape_case", path, f"{shape_id}.input_kwargs must be an object")
    init_spec = shape_range["init_kwargs"]
    if init is None and init_spec == {}:
        init_ok = True
    elif init == {} and init_spec is None:
        init_ok = True
    else:
        init_ok = _matches(init, init_spec, path)
    if not init_ok or not _matches(inputs, shape_range["input_kwargs"], path):
        _fail("shape_outside_range", path, f"Shape {shape_id} is outside shape_range")
    context = {**(init or {}), **inputs, "init_kwargs": init or {}, "input_kwargs": inputs}
    invariants = shape_range["cross_field_invariants"]
    if not isinstance(invariants, list) or not all(isinstance(item, str) for item in invariants):
        _fail("invalid_shape_invariant", path, "cross_field_invariants must be strings")
    for expression in invariants:
        _validate_invariant(expression, context, path)


def _decimal_string(value: object, path: Path, field: str) -> Decimal:
    if not isinstance(value, str):
        _fail("invalid_workload_provenance", path, f"{field} must be a decimal string")
    try:
        parsed = Decimal(value)
    except InvalidOperation as exc:
        _fail("invalid_workload_provenance", path, f"{field} is invalid: {exc}")
    if not parsed.is_finite() or parsed < 0:
        _fail("invalid_workload_provenance", path, f"{field} must be finite and non-negative")
    return parsed


def _validate_metadata(
    path: Path,
    metadata: Mapping[str, Any],
    cases: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _require_keys(
        metadata,
        {
            "schema_version",
            "display_name",
            "description",
            "operator_family",
            "tags",
            "benchmark_contract",
            "validation",
            "cases",
        },
        path,
    )
    extra_fields = set(metadata) - _ALLOWED_METADATA_FIELDS
    if extra_fields:
        _fail("unexpected_field", path, f"unexpected fields: {sorted(extra_fields)}")
    if metadata["schema_version"] not in {
        "atrex.collection_operator_metadata.v2",
        "atrex.collection_operator_metadata.v3",
    }:
        _fail("invalid_metadata", path, "unsupported schema_version")
    for field in ("display_name", "description", "operator_family"):
        if not isinstance(metadata[field], str) or not metadata[field].strip():
            _fail("invalid_metadata", path, f"{field} must be a non-empty string")
    for field in ("roofline_cost_model", "roofline_cost_model_evidence"):
        if field in metadata and (
            not isinstance(metadata[field], str) or not metadata[field].strip()
        ):
            _fail("invalid_metadata", path, f"{field} must be a non-empty string")
    tags = metadata["tags"]
    if not isinstance(tags, list) or not all(isinstance(tag, str) and tag.strip() for tag in tags):
        _fail("invalid_metadata", path, "tags must be non-empty strings")

    origin = metadata.get("origin")
    if origin is not None:
        if not isinstance(origin, Mapping):
            _fail("invalid_metadata", path, "origin must be an object")
        allowed_origin = {"framework", "module", "symbol", "version", "notes"}
        if set(origin) - allowed_origin:
            _fail(
                "invalid_metadata",
                path,
                f"origin has unexpected fields: {sorted(set(origin) - allowed_origin)}",
            )
        for k, v in origin.items():
            if not isinstance(v, str) or (k != "notes" and not v.strip()):
                _fail("invalid_metadata", path, f"origin.{k} must be a non-empty string")

    validation = metadata["validation"]
    if not isinstance(validation, Mapping) or set(validation) != {
        "correctness_scope",
        "evidence",
        "status",
    }:
        _fail("invalid_metadata", path, "validation record is incomplete")
    for field in ("correctness_scope", "status"):
        if not isinstance(validation[field], str) or not validation[field].strip():
            _fail("invalid_metadata", path, f"validation.{field} must be non-empty")
    evidence = validation["evidence"]
    if not isinstance(evidence, list) or not all(isinstance(item, str) for item in evidence):
        _fail("invalid_metadata", path, "validation.evidence must be strings")

    declared = metadata["benchmark_contract"]
    if not isinstance(declared, Mapping):
        _fail("missing_mutation_contract", path, "benchmark_contract must be an object")
    required_contract = {"mutates_inputs", "defined_outputs"}
    optional_contract = {
        "scratch_inputs",
        "output_mask_method",
        "input_device_policy",
        "correctness_tolerances",
        "correctness_min_cases",
    }
    if (
        not required_contract <= set(declared)
        or set(declared) - required_contract - optional_contract
    ):
        _fail(
            "missing_mutation_contract",
            path,
            "benchmark_contract requires mutates_inputs and defined_outputs; "
            "optional scratch_inputs/output_mask_method/input_device_policy/"
            "correctness_tolerances/correctness_min_cases",
        )
    if declared.get("input_device_policy", "move") not in {"move", "preserve"}:
        _fail("invalid_input_device_policy", path, "input_device_policy must be move or preserve")
    method = declared.get("output_mask_method")
    if method is not None and (
        not isinstance(method, str) or not method.isidentifier() or method.startswith("_")
    ):
        _fail(
            "invalid_output_mask_method",
            path,
            "output_mask_method must name a public reference method",
        )
    if "correctness_tolerances" in declared and (
        not isinstance(declared["correctness_tolerances"], Mapping)
        or not declared["correctness_tolerances"]
    ):
        _fail(
            "invalid_correctness_tolerances",
            path,
            "correctness_tolerances must be a non-empty object",
        )
    if "correctness_min_cases" in declared and (
        type(declared["correctness_min_cases"]) is not int or declared["correctness_min_cases"] < 1
    ):
        _fail("invalid_metadata", path, "correctness_min_cases must be a positive integer")

    mutates = declared["mutates_inputs"]
    scratch = declared.get("scratch_inputs", [])
    if not isinstance(mutates, list) or not all(isinstance(item, str) for item in mutates):
        _fail("missing_mutation_contract", path, "mutates_inputs must be a string array")
    if not isinstance(scratch, list) or not all(isinstance(item, str) for item in scratch):
        _fail("missing_mutation_contract", path, "scratch_inputs must be a string array")
    if set(mutates) & set(scratch):
        _fail(
            "missing_mutation_contract", path, "mutates_inputs and scratch_inputs must not overlap"
        )
    declared_writes = set(mutates) | set(scratch)
    expected_mutations = contract["mutated_parameters"]
    if expected_mutations - declared_writes or declared_writes - contract["forward_parameters"]:
        _fail(
            "missing_mutation_contract",
            path,
            (
                f"declared writes {sorted(declared_writes)} incompatible with "
                f"source mutations {sorted(expected_mutations)}"
            ),
        )
    if not isinstance(declared["defined_outputs"], Mapping):
        _fail("missing_mutation_contract", path, "defined_outputs must be an object")

    metadata_cases = metadata["cases"]
    if not isinstance(metadata_cases, Mapping) or set(metadata_cases) != set(cases):
        _fail("orphan_shape_id", path, "metadata.cases Shape IDs do not match shape_cases.json")
    for shape_id, case in cases.items():
        record = metadata_cases[shape_id]
        if not isinstance(record, Mapping):
            _fail("invalid_metadata", path, f"cases[{shape_id!r}] must be an object")
        if "current_case_sha256" in record and record["current_case_sha256"] != canonical_sha256(
            case
        ):
            _fail("case_hash_mismatch", path, f"case SHA-256 mismatch for {shape_id}")
        artifact = record.get("input_artifact")
        if artifact is not None:
            if not isinstance(artifact, Mapping) or set(artifact) != {
                "url",
                "sha256",
                "size_bytes",
                "tensor_keys",
            }:
                _fail("invalid_metadata", path, f"cases[{shape_id!r}].input_artifact is incomplete")
            if not isinstance(artifact["url"], str) or not artifact["url"].startswith("https://"):
                _fail(
                    "invalid_metadata",
                    path,
                    f"cases[{shape_id!r}].input_artifact.url must be https://",
                )
            if not _SHA256_RE.fullmatch(str(artifact["sha256"])):
                _fail(
                    "invalid_metadata",
                    path,
                    f"cases[{shape_id!r}].input_artifact.sha256 is invalid",
                )
            if type(artifact["size_bytes"]) is not int or artifact["size_bytes"] <= 0:
                _fail(
                    "invalid_metadata",
                    path,
                    f"cases[{shape_id!r}].input_artifact.size_bytes must be positive int",
                )
            keys = artifact["tensor_keys"]
            if (
                not isinstance(keys, list)
                or not keys
                or not all(isinstance(k, str) and k for k in keys)
            ):
                _fail(
                    "invalid_metadata",
                    path,
                    f"cases[{shape_id!r}].input_artifact.tensor_keys must be non-empty strings",
                )

    provenance = metadata.get("workload_provenance")
    if provenance is not None:
        if not isinstance(provenance, Mapping) or set(provenance) != {"source", "cases", "totals"}:
            _fail(
                "invalid_workload_provenance",
                path,
                "workload_provenance must contain source, cases, totals",
            )
        source = provenance["source"]
        if not isinstance(source, Mapping) or set(source) != {"kind", "method", "sha256"}:
            _fail("invalid_workload_provenance", path, "workload_provenance.source is incomplete")
        if not _SHA256_RE.fullmatch(str(source.get("sha256", ""))):
            _fail(
                "invalid_workload_provenance", path, "workload_provenance.source.sha256 is invalid"
            )
        rows = provenance["cases"]
        totals = provenance["totals"]
        if (
            not isinstance(rows, Mapping)
            or set(rows) != set(cases)
            or not isinstance(totals, Mapping)
        ):
            _fail(
                "invalid_workload_provenance",
                path,
                "workload_provenance case IDs or totals incomplete",
            )
        call_total = 0
        duration_total = Decimal(0)
        for shape_id, row in rows.items():
            if not isinstance(row, Mapping) or set(row) != {
                "observed_call_count",
                "observed_duration_us",
            }:
                _fail("invalid_workload_provenance", path, f"invalid row {shape_id}")
            count = row["observed_call_count"]
            if type(count) is not int or count < 0:
                _fail("invalid_workload_provenance", path, "call count must be non-negative")
            call_total += count
            duration_total += _decimal_string(row["observed_duration_us"], path, "duration")
        if (
            totals.get("observed_call_count") != call_total
            or _decimal_string(totals.get("observed_duration_us"), path, "total duration")
            != duration_total
        ):
            _fail("invalid_workload_provenance", path, "totals do not conserve case rows")


def _validate_roofline(path: Path, roofline: Mapping[str, Any], cases: Mapping[str, Any]) -> None:
    if set(roofline) != {"shapes"}:
        _fail("invalid_roofline", path, "roofline.json must contain only top-level 'shapes'")
    shapes = roofline["shapes"]
    if not isinstance(shapes, Mapping) or set(shapes) != set(cases):
        _fail("orphan_shape_id", path, "roofline.json Shape IDs do not match shape_cases.json")
    for shape_id, entry in shapes.items():
        if not isinstance(entry, Mapping):
            _fail("invalid_roofline", path, f"shapes[{shape_id!r}] must be an object")
        for req in ("semantic_W_flops", "semantic_Q_read_bytes", "semantic_Q_write_bytes"):
            if req not in entry:
                _fail("invalid_roofline", path, f"shapes[{shape_id!r}] missing {req}")
        w_flops = entry["semantic_W_flops"]
        if w_flops is not None:
            if not isinstance(w_flops, Mapping):
                _fail(
                    "invalid_roofline",
                    path,
                    f"shapes[{shape_id!r}].semantic_W_flops must be mapping or null",
                )
            for dtype_key, val in w_flops.items():
                if val is not None and (
                    isinstance(val, bool) or not isinstance(val, (int, float)) or val < 0
                ):
                    _fail(
                        "invalid_roofline",
                        path,
                        f"invalid semantic_W_flops[{dtype_key!r}] for {shape_id}",
                    )
        for q_key in ("semantic_Q_read_bytes", "semantic_Q_write_bytes"):
            q_val = entry[q_key]
            if q_val is not None and (
                isinstance(q_val, bool) or not isinstance(q_val, (int, float)) or q_val < 0
            ):
                _fail("invalid_roofline", path, f"invalid {q_key} for {shape_id}")


def _validate_appearance(
    appearance: Path,
    operator_dir: Path,
    contract_cache: dict[tuple[Path, Path], dict[str, Any]],
) -> int:
    actual_files = {entry.name for entry in _safe_entries(appearance)}
    if not _APPEARANCE_REQUIRED_JSON <= actual_files:
        missing = sorted(_APPEARANCE_REQUIRED_JSON - actual_files)
        _fail("invalid_appearance", appearance, f"missing required files: {missing}")
    unexpected = actual_files - _APPEARANCE_ALLOWED_FILES
    if unexpected:
        _fail("invalid_appearance", appearance, f"unexpected files: {sorted(unexpected)}")

    if "input.py" in actual_files:
        effective_input = appearance / "input.py"
    elif (operator_dir / "input.py").is_file():
        effective_input = operator_dir / "input.py"
    else:
        _fail(
            "missing_input_generator",
            appearance,
            "neither collection-local input.py nor shared operator input.py exists",
        )

    contract = _operator_contract(operator_dir, input_path=effective_input, cache=contract_cache)

    if "solution.py" in actual_files:
        sol_tree = _python_tree(appearance / "solution.py")
        try:
            _function(sol_tree, "forward", class_name="Model")
        except LookupError as exc:
            _fail("invalid_solution_source", appearance / "solution.py", str(exc))

    cases_path = appearance / "shape_cases.json"
    cases = _load_json_object(cases_path)
    if not cases:
        _fail("invalid_shape_case", cases_path, "shape_cases.json must not be empty")
    fingerprints: set[str] = set()
    for shape_id, case in cases.items():
        if not isinstance(shape_id, str) or not shape_id or not isinstance(case, Mapping):
            _fail("invalid_shape_case", cases_path, "invalid Shape ID or case")
        fingerprint = canonical_sha256(case)
        if fingerprint in fingerprints:
            _fail("duplicate_shape_case", cases_path, "duplicate canonical Shape cases")
        fingerprints.add(fingerprint)
        inputs = case.get("input_kwargs")
        init = case.get("init_kwargs")
        if not isinstance(inputs, Mapping) or (init is not None and not isinstance(init, Mapping)):
            _fail("invalid_shape_case", cases_path, f"invalid Shape {shape_id}")
        supplied = set(inputs)
        if (
            not contract["required_inputs"] <= supplied
            or not supplied <= contract["input_parameters"]
        ):
            _fail("invalid_shape_case", cases_path, f"Shape {shape_id} does not bind input.py")
        supplied_init = set(init or {})
        if (
            not contract["required_init"] <= supplied_init
            or not supplied_init <= contract["init_parameters"]
        ):
            _fail(
                "invalid_shape_case", cases_path, f"Shape {shape_id} does not bind Model.__init__"
            )
        duplicated_names = supplied & supplied_init
        if duplicated_names:
            _fail(
                "invalid_shape_case",
                cases_path,
                f"Shape {shape_id} repeats names in init/input kwargs: {sorted(duplicated_names)}",
            )

    shape_range_path = appearance / "shape_range.json"
    shape_range = _load_json_object(shape_range_path)
    for shape_id, case in cases.items():
        _validate_shape_range(shape_id, case, shape_range, shape_range_path)

    roofline_path = appearance / "roofline.json"
    roofline = _load_json_object(roofline_path)
    _reject_private_values(roofline, roofline_path)
    _validate_roofline(roofline_path, roofline, cases)

    metadata_path = appearance / "metadata.json"
    metadata = _load_json_object(metadata_path)
    _reject_private_values(metadata, metadata_path)
    _validate_metadata(metadata_path, metadata, cases, contract)

    return len(cases)


def validate_dataset(
    root: str | Path,
    *,
    hardware_dir: str | Path | None = None,
    allow_empty: bool = False,
    check_hardware_profiles: bool = True,
) -> ValidationSummary:
    """Validate an Atrex-Bench V2 dataset root (containing ``operators/`` and ``collections/``)."""
    dataset_root = Path(root)
    if not dataset_root.is_dir():
        _fail("invalid_dataset", dataset_root, "dataset root is missing")
    top_entries = {entry.name for entry in _safe_entries(dataset_root)}
    unexpected_top = top_entries - _TOP_LEVEL_ALLOWED
    if unexpected_top:
        _fail(
            "invalid_dataset",
            dataset_root,
            f"unexpected top-level entries: {sorted(unexpected_top)}",
        )
    if not {"operators", "collections"} <= top_entries:
        _fail(
            "invalid_dataset", dataset_root, "dataset root must contain operators/ and collections/"
        )

    operators_root = dataset_root / "operators"
    collections_root = dataset_root / "collections"
    operator_dirs = [entry for entry in _safe_entries(operators_root) if entry.is_dir()]
    collection_dirs = [entry for entry in _safe_entries(collections_root) if entry.is_dir()]

    if not operator_dirs and not collection_dirs:
        if allow_empty:
            return ValidationSummary(0, 0, 0, 0)
        _fail("empty_dataset", dataset_root, "dataset has no operators or collections")
    if not operator_dirs:
        _fail("invalid_dataset", operators_root, "no shared Operators found")
    if not collection_dirs:
        _fail("invalid_dataset", collections_root, "no Collections found")

    known_hardware_ids: set[str] | None = None
    if check_hardware_profiles and hardware_dir is not None:
        known_hardware_ids = _load_hardware_profile_ids(Path(hardware_dir))

    operator_paths: dict[str, Path] = {}
    contract_cache: dict[tuple[Path, Path], dict[str, Any]] = {}
    for operator_dir in operator_dirs:
        if not OPERATOR_ID_RE.fullmatch(operator_dir.name):
            _fail("invalid_operator_id", operator_dir, "invalid Operator ID (must be snake_case)")
        files = {entry.name for entry in _safe_entries(operator_dir)}
        if not _OPERATOR_REQUIRED_FILES <= files or files - _OPERATOR_ALLOWED_FILES:
            _fail(
                "invalid_operator_source",
                operator_dir,
                "Operator must contain reference.py and optional input.py only",
            )
        ref_tree = _python_tree(operator_dir / "reference.py")
        try:
            _function(ref_tree, "forward", class_name="Model")
        except LookupError as exc:
            _fail("invalid_operator_source", operator_dir / "reference.py", str(exc))
        if "input.py" in files:
            _operator_contract(
                operator_dir, input_path=operator_dir / "input.py", cache=contract_cache
            )
        operator_paths[operator_dir.name] = operator_dir

    used_operators: set[str] = set()
    appearance_count = 0
    shape_count = 0
    for collection_dir in collection_dirs:
        if _LEGACY_CONTENT_DIR_RE.fullmatch(collection_dir.name):
            _fail(
                "invalid_collection_id",
                collection_dir,
                "Collection directory name must use semantic naming, not a content hash",
            )
        if not COLLECTION_ID_RE.fullmatch(collection_dir.name):
            _fail(
                "invalid_collection_id",
                collection_dir,
                "Collection directory name must be snake_case",
            )
        entries = {entry.name for entry in _safe_entries(collection_dir)}
        if not _COLLECTION_REQUIRED <= entries or entries - _COLLECTION_ALLOWED:
            _fail(
                "invalid_collection",
                collection_dir,
                f"invalid Collection entries: {sorted(entries)}",
            )
        manifest_path = collection_dir / "collection.json"
        manifest = _load_json_object(manifest_path)
        _reject_private_values(manifest, manifest_path)
        _validate_collection(manifest_path, manifest, known_hardware_ids=known_hardware_ids)

        appearances = [
            entry for entry in _safe_entries(collection_dir / "operators") if entry.is_dir()
        ]
        if not appearances:
            _fail("invalid_collection", collection_dir, "Collection has no Operator appearances")
        for appearance in appearances:
            operator_dir = operator_paths.get(appearance.name)
            if operator_dir is None:
                _fail(
                    "missing_operator_definition",
                    appearance,
                    f"missing shared Operator definition data/operators/{appearance.name}/",
                )
            used_operators.add(appearance.name)
            appearance_count += 1
            shape_count += _validate_appearance(appearance, operator_dir, contract_cache)

    unused = set(operator_paths) - used_operators
    if unused:
        _fail(
            "unused_operator_definition",
            operators_root,
            f"unused Operator definitions: {sorted(unused)}",
        )
    return ValidationSummary(
        operator_count=len(operator_paths),
        collection_count=len(collection_dirs),
        appearance_count=appearance_count,
        shape_case_count=shape_count,
    )
