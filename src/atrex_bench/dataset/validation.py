"""Whole-dataset validation for the Atrex-Bench V2 (Operator + Collection) schema."""

from __future__ import annotations

import ast
import hashlib
import ipaddress
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

OPERATOR_ID_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")
COLLECTION_ID_RE = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)+$")
SHAPE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_LEGACY_CONTENT_DIR_RE = re.compile(r"^collection-[0-9a-f]{12}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_VALID_BOTTLENECKS = {"compute", "memory", "balanced", "no_compute", "communication"}
_EMBEDDED_PRIVATE_RE = re.compile(
    r"(?:^|[\s\"'(=,:;])(?:/(?:Users|home|root|etc|var|opt)/|~/|[A-Za-z]:[\\/])"
    r"|\\\\[A-Za-z0-9._-]+\\[A-Za-z0-9._$-]+"
    r"|\b[a-z0-9.-]*alibaba-inc\.com\b"
    r"|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:internal|corp|lan|local)\b",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s\"'<>)\]]+")
_IPV4_CANDIDATE_RE = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3})(?![\d.])")
_IPV6_CANDIDATE_RE = re.compile(
    r"(?<![0-9A-Fa-f:])([0-9A-Fa-f]{0,4}(?::[0-9A-Fa-f]{0,4}){2,7})(?![0-9A-Fa-f:])"
)
_MAX_INVARIANT_LEN = 512
_MAX_INVARIANT_NODES = 128
_MAX_INVARIANT_DEPTH = 16
_MAX_INVARIANT_COLLECTION = 10_000
_MAX_JSON_DEPTH = 64

_TOP_LEVEL_ALLOWED = {"operators", "collections", "README.md", ".gitkeep"}
_OPERATOR_ALLOWED_FILES = {"reference.py"}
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
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"value is not canonical JSON: {exc}") from exc


def _normalize_dedup_value(value: object, *, _depth: int = 0) -> object:
    """Normalize integral floats (``16.0 -> 16``) so dedup matches ``_json_eq``."""
    if _depth > _MAX_JSON_DEPTH:
        raise ValueError("JSON nesting depth exceeds limit")
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    if isinstance(value, list):
        return [_normalize_dedup_value(item, _depth=_depth + 1) for item in value]
    if isinstance(value, Mapping):
        return {k: _normalize_dedup_value(v, _depth=_depth + 1) for k, v in value.items()}
    return value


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
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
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


def _is_safe_public_https_url(value: str) -> bool:
    if not value.startswith("https://") or "\\" in value or "%2e" in value.lower():
        return False
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if ".." in parsed.path.split("/"):
        return False
    host = parsed.hostname.lower().rstrip(".")
    if (
        host in {"localhost"}
        or host.endswith((".local", ".internal", ".corp", ".lan", ".alibaba-inc.com"))
        or host == "alibaba-inc.com"
    ):
        return False
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return "." in host
    return False


def _contains_private_ip(value: str) -> bool:
    for pattern in (_IPV4_CANDIDATE_RE, _IPV6_CANDIDATE_RE):
        for match in pattern.finditer(value):
            token = match.group(1)
            try:
                addr = ipaddress.ip_address(token)
            except ValueError:
                continue
            if (
                addr.is_private
                or addr.is_loopback
                or addr.is_link_local
                or addr.is_unspecified
                or addr.is_reserved
                or addr.is_multicast
            ):
                return True
    return False


def _reject_private_values(
    value: object,
    path: Path,
    field: str = "",
    *,
    allow_input_artifact_url: bool = False,
    _path_trail: tuple[str, ...] = (),
    _depth: int = 0,
) -> None:
    if _depth > _MAX_JSON_DEPTH:
        _fail("invalid_json", path, f"{field or 'document'} exceeds max JSON nesting depth")
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_str = str(key)
            _reject_private_values(
                key_str,
                path,
                field or key_str,
                allow_input_artifact_url=False,
                _depth=_depth + 1,
            )
            _reject_private_values(
                child,
                path,
                key_str,
                allow_input_artifact_url=allow_input_artifact_url,
                _path_trail=(*_path_trail, key_str),
                _depth=_depth + 1,
            )
    elif isinstance(value, list):
        for child in value:
            _reject_private_values(
                child,
                path,
                field,
                allow_input_artifact_url=allow_input_artifact_url,
                _path_trail=_path_trail,
                _depth=_depth + 1,
            )
    elif isinstance(value, str):
        # Every URL embedded in any string must be a safe public https:// URL.
        urls = _URL_RE.findall(value)
        has_unsafe_url = False
        if "://" in value:
            if not urls or any(not _is_safe_public_https_url(url) for url in urls):
                has_unsafe_url = True
        # Strip validated safe public URLs before path-segment traversal check,
        # while always scanning the full original string for private IPs and
        # corporate domains (catching leaks even inside URL query parameters).
        non_url_text = _URL_RE.sub("", value) if (urls and not has_unsafe_url) else value
        path_parts = non_url_text.replace("\\", "/").split("/")
        looks_private = (
            has_unsafe_url
            or value.startswith(("/", "~/"))
            or ".." in path_parts
            or re.match(r"^[A-Za-z]:[\\/]", value) is not None
            or _EMBEDDED_PRIVATE_RE.search(value) is not None
            or _contains_private_ip(value)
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
    except (OSError, UnicodeError, SyntaxError, MemoryError, RecursionError) as exc:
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


_MUTATING_METHODS = frozenset(
    {
        "append",
        "extend",
        "insert",
        "pop",
        "remove",
        "clear",
        "sort",
        "reverse",
        "update",
        "setdefault",
        "add",
        "discard",
    }
)


def _iter_own_scope_nodes(function: ast.FunctionDef) -> list[ast.AST]:
    """Walk statements/expressions in *function* without entering nested scopes."""
    visited: list[ast.AST] = []
    stack: list[ast.AST] = list(reversed(function.body))
    while stack:
        node = stack.pop()
        visited.append(node)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        children = list(ast.iter_child_nodes(node))
        stack.extend(reversed(children))
    return visited


def _dict_expr_keys(expr: ast.AST, local_dicts: Mapping[str, set[str] | None]) -> set[str] | None:
    if isinstance(expr, ast.Dict):
        keys: set[str] = set()
        for key in expr.keys:
            if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                return None
            keys.add(key.value)
        return keys
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "dict"
        and not expr.args
        and all(kw.arg is not None for kw in expr.keywords)
    ):
        return {kw.arg for kw in expr.keywords if kw.arg is not None}
    if isinstance(expr, ast.Name) and expr.id in local_dicts:
        val = local_dicts[expr.id]
        return set(val) if val is not None else None
    return None


def _returned_dict_keys(function: ast.FunctionDef) -> set[str] | None:
    """Statically resolve the returned dict keys of ``_make_inputs`` (fail-closed)."""
    local_dicts: dict[str, set[str] | None] = {}
    own_nodes = _iter_own_scope_nodes(function)
    for node in own_nodes:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                local_dicts[target.id] = _dict_expr_keys(node.value, local_dicts)
            elif (
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Name)
                and target.value.id in local_dicts
            ):
                existing = local_dicts[target.value.id]
                if (
                    existing is not None
                    and isinstance(target.slice, ast.Constant)
                    and isinstance(target.slice.value, str)
                ):
                    existing.add(target.slice.value)
                else:
                    local_dicts[target.value.id] = None
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.value is not None
        ):
            local_dicts[node.target.id] = _dict_expr_keys(node.value, local_dicts)

    returns = [node for node in own_nodes if isinstance(node, ast.Return)]
    if not returns:
        return None
    resolved_sets: list[set[str]] = []
    for ret in returns:
        if ret.value is None:
            return None
        keys = _dict_expr_keys(ret.value, local_dicts)
        if keys is None:
            return None
        resolved_sets.append(keys)
    first = resolved_sets[0]
    if any(s != first for s in resolved_sets[1:]):
        return None
    return first


def _root_name(value: ast.AST) -> str | None:
    while isinstance(value, (ast.Attribute, ast.Subscript)):
        value = value.value
    return value.id if isinstance(value, ast.Name) else None


def _direct_mutated_names(function: ast.FunctionDef) -> set[str]:
    own_nodes = _iter_own_scope_nodes(function)
    aliases: dict[str, str] = {}
    for node in own_nodes:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Name)
        ):
            src = aliases.get(node.value.id, node.value.id)
            aliases[node.targets[0].id] = src

    def _resolve(name: str | None) -> str | None:
        if name is None:
            return None
        return aliases.get(name, name)

    mutated: set[str] = set()
    for node in own_nodes:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            is_inplace = (attr.endswith("_") and not attr.startswith("__")) or (
                attr in _MUTATING_METHODS
            )
            if is_inplace:
                name = _resolve(_root_name(node.func.value))
                if name:
                    mutated.add(name)
        elif isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, (ast.Subscript, ast.Attribute)):
                    name = _resolve(_root_name(target))
                    if name:
                        mutated.add(name)
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                if isinstance(target, (ast.Subscript, ast.Attribute)):
                    name = _resolve(_root_name(target))
                    if name:
                        mutated.add(name)
    return mutated


def _mutated_parameters(
    function: ast.FunctionDef, *, reference_tree: ast.Module | None = None
) -> set[str]:
    mutated = _direct_mutated_names(function)
    if reference_tree is None:
        return mutated
    # 1-hop local helper propagation for module-level functions and Model methods.
    helper_mutated_slots: dict[str, tuple[list[str], set[str]]] = {}
    for node in reference_tree.body:
        if isinstance(node, ast.FunctionDef):
            param_names = [a.arg for a in list(node.args.posonlyargs) + list(node.args.args)]
            helper_mutated_slots[node.name] = (param_names, _direct_mutated_names(node))
        elif isinstance(node, ast.ClassDef) and node.name == "Model":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name != "forward":
                    param_names = [
                        a.arg for a in list(item.args.posonlyargs) + list(item.args.args)
                    ]
                    if param_names and param_names[0] == "self":
                        param_names = param_names[1:]
                    helper_mutated_slots[f"self.{item.name}"] = (
                        param_names,
                        _direct_mutated_names(item),
                    )
    for node in _iter_own_scope_nodes(function):
        if not isinstance(node, ast.Call):
            continue
        callee: str | None = None
        if isinstance(node.func, ast.Name):
            callee = node.func.id
        elif (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "self"
        ):
            callee = f"self.{node.func.attr}"
        if callee not in helper_mutated_slots:
            continue
        param_names, helper_muts = helper_mutated_slots[callee]
        for idx, arg in enumerate(node.args):
            if idx < len(param_names) and param_names[idx] in helper_muts:
                arg_name = _root_name(arg)
                if arg_name:
                    mutated.add(arg_name)
        for kw in node.keywords:
            if kw.arg in helper_muts:
                arg_name = _root_name(kw.value)
                if arg_name:
                    mutated.add(arg_name)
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
    input_has_varkw = make_inputs.args.kwarg is not None
    forward_parameters, required_forward = _parameters(forward, drop_self=True)
    try:
        constructor = _function(reference_tree, "__init__", class_name="Model")
    except LookupError:
        init_parameters: set[str] = set()
        required_init: set[str] = set()
        init_has_varkw = False
    else:
        init_parameters, required_init = _parameters(constructor, drop_self=True)
        init_has_varkw = constructor.args.kwarg is not None
    returned = _returned_dict_keys(make_inputs)
    if returned is None:
        _fail(
            "unverifiable_input_contract",
            input_path,
            "_make_inputs must statically return a dict with string keys matching Model.forward",
        )
    if not (required_forward <= returned <= forward_parameters):
        _fail(
            "abi_incompatible_false_sharing",
            operator_dir,
            "input.py returned keys do not match Model.forward parameters: "
            f"{sorted(returned)} vs required={sorted(required_forward)} "
            f"all={sorted(forward_parameters)}",
        )
    contract = {
        "input_parameters": input_parameters,
        "required_inputs": required_inputs,
        "input_has_varkw": input_has_varkw,
        "init_parameters": init_parameters,
        "required_init": required_init,
        "init_has_varkw": init_has_varkw,
        "forward_parameters": forward_parameters,
        "mutated_parameters": (
            _mutated_parameters(forward, reference_tree=reference_tree) & forward_parameters
        ),
    }
    cache[key] = contract
    return contract


def _normalize_hw_id(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")


def _load_hardware_profile_ids(hardware_dir: Path) -> set[str]:
    if not hardware_dir.is_dir():
        _fail(
            "missing_hardware_dir",
            hardware_dir,
            f"hardware profile directory not found: {hardware_dir}",
        )
    ids: set[str] = set()
    yaml_paths = sorted(
        p for p in hardware_dir.iterdir() if p.is_file() and p.suffix.lower() in {".yaml", ".yml"}
    )
    for yaml_path in yaml_paths:
        ids.add(_normalize_hw_id(yaml_path.stem))
        try:
            raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            _fail(
                "invalid_hardware_profile",
                yaml_path,
                f"failed to parse hardware profile YAML: {exc}",
            )
        if not isinstance(raw, Mapping):
            _fail(
                "invalid_hardware_profile",
                yaml_path,
                "hardware profile YAML must contain a top-level mapping",
            )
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
    if not isinstance(value["stage"], str) or value["stage"] not in {"prefill", "decode", "hybrid"}:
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
    if "manifest_sha256" in source and (
        not isinstance(source["manifest_sha256"], str)
        or not _SHA256_RE.fullmatch(source["manifest_sha256"])
    ):
        _fail("invalid_collection", path, "source.manifest_sha256 is invalid")
    for obj_field in ("shape_observation", "deployment_snapshot"):
        if obj_field in source and not isinstance(source[obj_field], Mapping):
            _fail("invalid_collection", path, f"source.{obj_field} must be an object")


def _is_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def _is_nonneg_int(value: object) -> bool:
    return type(value) is int and value >= 0


def _json_eq(left: object, right: object, *, _depth: int = 0) -> bool:
    if _depth > _MAX_JSON_DEPTH:
        raise ValueError("JSON nesting depth exceeds limit")
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is bool and type(right) is bool and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_eq(a, b, _depth=_depth + 1) for a, b in zip(left, right)
        )
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return set(left) == set(right) and all(
            _json_eq(left[k], right[k], _depth=_depth + 1) for k in left
        )
    return type(left) is type(right) and left == right


_ALLOCATING_INVARIANT_FUNCTIONS = frozenset({"set", "sorted"})


def _eval_invariant_node(
    node: ast.AST,
    context: Mapping[str, Any],
    path: Path,
    depth: int,
) -> Any:
    if depth > _MAX_INVARIANT_DEPTH:
        _fail("invalid_shape_invariant", path, "invariant expression nesting too deep")
    if isinstance(node, ast.Expression):
        return _eval_invariant_node(node.body, context, path, depth + 1)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return context[node.id]
    if isinstance(node, ast.List):
        return [_eval_invariant_node(elt, context, path, depth + 1) for elt in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_invariant_node(elt, context, path, depth + 1) for elt in node.elts)
    if isinstance(node, ast.UnaryOp):
        operand = _eval_invariant_node(node.operand, context, path, depth + 1)
        if isinstance(node.op, ast.Not):
            return not operand
        if not _is_number(operand):
            _fail("invalid_shape_invariant", path, "unary '-' requires a numeric operand")
        return -operand
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            val: Any = True
            for child in node.values:
                val = _eval_invariant_node(child, context, path, depth + 1)
                if not val:
                    return val
            return val
        val = False
        for child in node.values:
            val = _eval_invariant_node(child, context, path, depth + 1)
            if val:
                return val
        return val
    if isinstance(node, ast.BinOp):
        left = _eval_invariant_node(node.left, context, path, depth + 1)
        right = _eval_invariant_node(node.right, context, path, depth + 1)
        if not (_is_number(left) and _is_number(right)):
            _fail("invalid_shape_invariant", path, "arithmetic requires numeric operands")
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        return left % right
    if isinstance(node, ast.Compare):
        left = _eval_invariant_node(node.left, context, path, depth + 1)
        for op, comparator in zip(node.ops, node.comparators):
            right = _eval_invariant_node(comparator, context, path, depth + 1)
            if isinstance(op, ast.Eq):
                ok = left == right
            elif isinstance(op, ast.NotEq):
                ok = left != right
            elif isinstance(op, ast.Lt):
                ok = left < right
            elif isinstance(op, ast.LtE):
                ok = left <= right
            elif isinstance(op, ast.Gt):
                ok = left > right
            elif isinstance(op, ast.GtE):
                ok = left >= right
            elif isinstance(op, ast.In):
                ok = left in right
            else:
                ok = left not in right
            if not ok:
                return False
            left = right
        return True
    if isinstance(node, ast.Subscript):
        target = _eval_invariant_node(node.value, context, path, depth + 1)
        index = _eval_invariant_node(node.slice, context, path, depth + 1)
        return target[index]
    assert isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    fn_name = node.func.id
    fn = _INVARIANT_FUNCTIONS[fn_name]
    args = [_eval_invariant_node(arg, context, path, depth + 1) for arg in node.args]
    if fn_name in _ALLOCATING_INVARIANT_FUNCTIONS:
        for arg in args:
            if isinstance(arg, (list, tuple, set, Mapping, str)) and (
                len(arg) > _MAX_INVARIANT_COLLECTION
            ):
                _fail("invalid_shape_invariant", path, "collection size exceeds invariant limit")
    return fn(*args)


def _is_valid_subscript_slice(slice_node: ast.AST) -> bool:
    if isinstance(slice_node, ast.Constant):
        return True
    return (
        isinstance(slice_node, ast.UnaryOp)
        and isinstance(slice_node.op, ast.USub)
        and isinstance(slice_node.operand, ast.Constant)
        and type(slice_node.operand.value) is int
    )


def _validate_invariant(expression: str, context: Mapping[str, Any], path: Path) -> None:
    if len(expression) > _MAX_INVARIANT_LEN:
        _fail("invalid_shape_invariant", path, "invariant expression exceeds length limit")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        _fail("invalid_shape_invariant", path, str(exc))
    nodes = list(ast.walk(tree))
    if len(nodes) > _MAX_INVARIANT_NODES:
        _fail("invalid_shape_invariant", path, "invariant expression exceeds AST node limit")
    for node in nodes:
        if type(node) not in _ALLOWED_INVARIANT_NODES:
            _fail("invalid_shape_invariant", path, f"forbidden node {type(node).__name__}")
        if isinstance(node, ast.Call) and (
            not isinstance(node.func, ast.Name)
            or node.func.id not in _INVARIANT_FUNCTIONS
            or node.keywords
        ):
            _fail("invalid_shape_invariant", path, "forbidden call")
        if isinstance(node, ast.Subscript) and not _is_valid_subscript_slice(node.slice):
            _fail("invalid_shape_invariant", path, "subscript must use a constant")
    call_func_nodes = {id(n.func) for n in nodes if isinstance(n, ast.Call)}
    var_names = {
        n.id for n in nodes if isinstance(n, ast.Name) and id(n) not in call_func_nodes
    }
    unknown = var_names - set(context)
    if unknown:
        _fail("invalid_shape_invariant", path, f"unknown names: {sorted(unknown)}")
    try:
        result = _eval_invariant_node(tree, context, path, depth=0)
    except ValidationError:
        raise
    except Exception as exc:
        _fail("invalid_shape_invariant", path, f"evaluation failed: {exc}")
    if result is not True:
        _fail("invalid_shape_invariant", path, f"invariant is not true: {expression}")


_DOMAIN_SPEC_ALLOWED_KEYS = {
    "type",
    "min",
    "max",
    "values",
    "length",
    "min_length",
    "max_length",
    "items",
    "positions",
    "properties",
    "required",
}
_VALID_RANGE_TYPES = {"null", "integer", "number", "boolean", "string", "array", "object"}


def _validate_value_spec(spec: object, path: Path) -> None:
    if not isinstance(spec, Mapping):
        return
    has_type = "type" in spec
    has_one_of = "one_of" in spec
    if has_type and has_one_of:
        _fail("invalid_shape_range", path, "domain_spec cannot set both 'type' and 'one_of'")
    if has_one_of:
        if set(spec) != {"one_of"}:
            _fail("invalid_shape_range", path, "one_of domain_spec allows no sibling keys")
        choices = spec["one_of"]
        if not isinstance(choices, list) or not choices:
            _fail("invalid_shape_range", path, "one_of must be a non-empty list")
        for choice in choices:
            _validate_value_spec(choice, path)
        return
    if not has_type:
        for child in spec.values():
            _validate_value_spec(child, path)
        return
    extra = set(spec) - _DOMAIN_SPEC_ALLOWED_KEYS
    if extra:
        _fail("invalid_shape_range", path, f"unexpected domain_spec keys: {sorted(extra)}")
    kind = spec["type"]
    if not isinstance(kind, str) or kind not in _VALID_RANGE_TYPES:
        _fail("invalid_shape_range", path, f"unsupported range type {kind!r}")
    for bound in ("min", "max"):
        if bound in spec and not _is_number(spec[bound]):
            _fail("invalid_shape_range", path, f"domain_spec.{bound} must be numeric")
    if "values" in spec:
        vals = spec["values"]
        if not isinstance(vals, list) or not vals:
            _fail("invalid_shape_range", path, "domain_spec.values must be a non-empty list")
    if "length" in spec:
        ls = spec["length"]
        if isinstance(ls, Mapping):
            if set(ls) - {"min", "max"}:
                _fail("invalid_shape_range", path, "domain_spec.length allows only min/max")
            for k in ("min", "max"):
                if k in ls and not _is_nonneg_int(ls[k]):
                    _fail("invalid_shape_range", path, f"length.{k} must be non-negative int")
        elif not _is_nonneg_int(ls):
            _fail("invalid_shape_range", path, "domain_spec.length must be int or {min,max}")
    for lk in ("min_length", "max_length"):
        if lk in spec and not _is_nonneg_int(spec[lk]):
            _fail("invalid_shape_range", path, f"domain_spec.{lk} must be non-negative int")
    if "items" in spec:
        _validate_value_spec(spec["items"], path)
    if "positions" in spec:
        positions = spec["positions"]
        if not isinstance(positions, list):
            _fail("invalid_shape_range", path, "domain_spec.positions must be a list")
        for pos in positions:
            _validate_value_spec(pos, path)
    if "properties" in spec:
        props = spec["properties"]
        if not isinstance(props, Mapping):
            _fail("invalid_shape_range", path, "domain_spec.properties must be an object")
        for child in props.values():
            _validate_value_spec(child, path)
    if "required" in spec:
        req = spec["required"]
        if not isinstance(req, list) or not all(isinstance(k, str) for k in req):
            _fail("invalid_shape_range", path, "domain_spec.required must be a string list")


def _matches(value: object, spec: object, path: Path, *, _depth: int = 0) -> bool:
    if _depth > _MAX_JSON_DEPTH:
        _fail("invalid_shape_range", path, "value_spec nesting exceeds maximum depth")
    if not isinstance(spec, Mapping):
        try:
            return _json_eq(value, spec, _depth=_depth)
        except ValueError as exc:
            _fail("invalid_shape_range", path, str(exc))
    if "type" not in spec and "one_of" not in spec:
        return (
            isinstance(value, Mapping)
            and set(value) == set(spec)
            and all(
                _matches(value[key], child, path, _depth=_depth + 1) for key, child in spec.items()
            )
        )
    if "one_of" in spec:
        choices = spec["one_of"]
        return isinstance(choices, list) and any(
            _matches(value, choice, path, _depth=_depth + 1) for choice in choices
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
        return "values" not in spec or any(_json_eq(value, item) for item in spec["values"])
    if kind == "number":
        if not _is_number(value):
            return False
        if "min" in spec and value < spec["min"]:
            return False
        if "max" in spec and value > spec["max"]:
            return False
        return "values" not in spec or any(_json_eq(value, item) for item in spec["values"])
    if kind == "boolean":
        return isinstance(value, bool) and (
            "values" not in spec or any(_json_eq(value, item) for item in spec["values"])
        )
    if kind == "string":
        return isinstance(value, str) and (
            "values" not in spec or any(_json_eq(value, item) for item in spec["values"])
        )
    if kind == "array":
        if not isinstance(value, list):
            return False
        length_spec = spec.get("length")
        if type(length_spec) is int:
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
            return all(
                _matches(item, pos_spec, path, _depth=_depth + 1)
                for item, pos_spec in zip(value, positions)
            )
        if "items" not in spec:
            return True
        return all(_matches(item, spec["items"], path, _depth=_depth + 1) for item in value)
    if kind == "object":
        if not isinstance(value, Mapping):
            return False
        properties = spec.get("properties")
        if properties is None:
            required = spec.get("required")
            if required is None:
                return True
            return (
                isinstance(required, list)
                and all(isinstance(key, str) for key in required)
                and set(required) <= set(value)
            )
        if not isinstance(properties, Mapping):
            return False
        required = spec.get("required", list(properties))
        return (
            isinstance(required, list)
            and all(isinstance(key, str) for key in required)
            and set(required) <= set(value) <= set(properties)
            and all(
                _matches(child, properties[key], path, _depth=_depth + 1)
                for key, child in value.items()
            )
        )
    _fail("invalid_shape_range", path, f"unsupported range type {kind!r}")


def _validate_kwargs_spec_structure(
    kwargs_spec: object,
    path: Path,
    field: str,
    *,
    allow_null: bool = False,
) -> None:
    if kwargs_spec is None and allow_null:
        return
    if not isinstance(kwargs_spec, Mapping):
        _fail("invalid_shape_range", path, f"{field} must be an object")
    for child in kwargs_spec.values():
        _validate_value_spec(child, path)


def _match_kwargs_mapping(
    actual: Mapping[str, Any],
    spec_map: Mapping[str, Any],
    path: Path,
) -> bool:
    if set(actual) != set(spec_map):
        return False
    return all(_matches(actual[key], spec_map[key], path) for key in spec_map)


def _validate_shape_range(
    shape_id: str,
    case: Mapping[str, Any],
    shape_range: Mapping[str, Any],
    path: Path,
) -> None:
    _require_keys(
        shape_range, {"init_kwargs", "input_kwargs", "cross_field_invariants"}, path, exact=True
    )
    _validate_kwargs_spec_structure(
        shape_range["init_kwargs"], path, "init_kwargs", allow_null=True
    )
    _validate_kwargs_spec_structure(
        shape_range["input_kwargs"], path, "input_kwargs", allow_null=False
    )
    _require_keys(case, {"init_kwargs", "input_kwargs"}, path, exact=True)
    init = case["init_kwargs"]
    inputs = case["input_kwargs"]
    init_spec = shape_range["init_kwargs"]
    if init is None and (init_spec is None or init_spec == {}):
        init_ok = True
    elif init == {} and init_spec is None:
        init_ok = True
    elif isinstance(init, Mapping) and isinstance(init_spec, Mapping):
        init_ok = _match_kwargs_mapping(init, init_spec, path)
    else:
        init_ok = False
    if not init_ok or not _match_kwargs_mapping(inputs, shape_range["input_kwargs"], path):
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
    if not isinstance(metadata["schema_version"], str) or metadata["schema_version"] not in {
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
    policy = declared.get("input_device_policy", "move")
    if not isinstance(policy, str) or policy not in {"move", "preserve"}:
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
        if "SOL_time_ms" in entry and entry["SOL_time_ms"] is not None:
            sol_map = entry["SOL_time_ms"]
            if not isinstance(sol_map, Mapping):
                _fail("invalid_roofline", path, f"shapes[{shape_id!r}].SOL_time_ms must be object")
            for sku, sol_val in sol_map.items():
                if not isinstance(sku, str) or not sku.strip():
                    _fail("invalid_roofline", path, f"invalid SOL_time_ms key for {shape_id}")
                if sol_val is not None and (not _is_number(sol_val) or sol_val < 0):
                    _fail(
                        "invalid_roofline",
                        path,
                        f"invalid SOL_time_ms[{sku!r}] for {shape_id}",
                    )
        if "bottleneck" in entry and entry["bottleneck"] is not None:
            bn = entry["bottleneck"]
            if not isinstance(bn, str) or bn not in _VALID_BOTTLENECKS:
                _fail(
                    "invalid_roofline",
                    path,
                    f"invalid bottleneck {entry['bottleneck']!r} for {shape_id}",
                )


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

    if "input.py" not in actual_files:
        _fail(
            "missing_input_generator",
            appearance,
            "collection operator appearance is missing required input.py",
        )
    effective_input = appearance / "input.py"

    contract = _operator_contract(operator_dir, input_path=effective_input, cache=contract_cache)

    if "solution.py" in actual_files:
        sol_tree = _python_tree(appearance / "solution.py")
        try:
            _function(sol_tree, "forward", class_name="Model")
        except LookupError as exc:
            _fail("invalid_solution_source", appearance / "solution.py", str(exc))

    cases_path = appearance / "shape_cases.json"
    cases = _load_json_object(cases_path)
    _reject_private_values(cases, cases_path)
    if not cases:
        _fail("invalid_shape_case", cases_path, "shape_cases.json must not be empty")
    fingerprints: set[str] = set()
    for shape_id, case in cases.items():
        if (
            not isinstance(shape_id, str)
            or shape_id in {".", ".."}
            or not SHAPE_ID_RE.fullmatch(shape_id)
            or not isinstance(case, Mapping)
        ):
            _fail("invalid_shape_case", cases_path, f"invalid Shape ID or case: {shape_id!r}")
        try:
            fingerprint = canonical_sha256(_normalize_dedup_value(case))
        except ValueError as exc:
            _fail("invalid_shape_case", cases_path, str(exc))
        if fingerprint in fingerprints:
            _fail("duplicate_shape_case", cases_path, "duplicate canonical Shape cases")
        fingerprints.add(fingerprint)
        inputs = case.get("input_kwargs")
        init = case.get("init_kwargs")
        if not isinstance(inputs, Mapping) or (init is not None and not isinstance(init, Mapping)):
            _fail("invalid_shape_case", cases_path, f"invalid Shape {shape_id}")
        supplied = set(inputs)
        if not contract["required_inputs"] <= supplied or (
            not contract["input_has_varkw"] and not supplied <= contract["input_parameters"]
        ):
            _fail("invalid_shape_case", cases_path, f"Shape {shape_id} does not bind input.py")
        supplied_init = set(init or {})
        if not contract["required_init"] <= supplied_init or (
            not contract["init_has_varkw"] and not supplied_init <= contract["init_parameters"]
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
    _reject_private_values(shape_range, shape_range_path)
    for shape_id, case in cases.items():
        _validate_shape_range(shape_id, case, shape_range, shape_range_path)

    roofline_path = appearance / "roofline.json"
    roofline = _load_json_object(roofline_path)
    _reject_private_values(roofline, roofline_path)
    _validate_roofline(roofline_path, roofline, cases)

    metadata_path = appearance / "metadata.json"
    metadata = _load_json_object(metadata_path)
    _reject_private_values(metadata, metadata_path, allow_input_artifact_url=True)
    _validate_metadata(metadata_path, metadata, cases, contract)

    return len(cases)


def _require_subdir_entries(
    directory: Path,
    *,
    allowed_files: set[str],
    code: str,
) -> list[Path]:
    entries = _safe_entries(directory)
    unexpected = [e.name for e in entries if not e.is_dir() and e.name not in allowed_files]
    if unexpected:
        _fail(code, directory, f"unexpected non-directory entries: {sorted(unexpected)}")
    return [e for e in entries if e.is_dir()]


def validate_dataset(
    root: str | Path,
    *,
    hardware_dir: str | Path | None = None,
    allow_empty: bool = False,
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
    operator_dirs = _require_subdir_entries(
        operators_root, allowed_files={".gitkeep"}, code="invalid_dataset"
    )
    collection_dirs = _require_subdir_entries(
        collections_root, allowed_files={".gitkeep"}, code="invalid_dataset"
    )

    if not operator_dirs and not collection_dirs:
        if allow_empty:
            return ValidationSummary(0, 0, 0, 0)
        _fail("empty_dataset", dataset_root, "dataset has no operators or collections")
    if not operator_dirs:
        _fail("invalid_dataset", operators_root, "no shared Operators found")
    if not collection_dirs:
        _fail("invalid_dataset", collections_root, "no Collections found")

    known_hardware_ids: set[str] | None = None
    if hardware_dir is not None:
        known_hardware_ids = _load_hardware_profile_ids(Path(hardware_dir))

    operator_paths: dict[str, Path] = {}
    contract_cache: dict[tuple[Path, Path], dict[str, Any]] = {}
    for operator_dir in operator_dirs:
        if not OPERATOR_ID_RE.fullmatch(operator_dir.name):
            _fail("invalid_operator_id", operator_dir, "invalid Operator ID (must be snake_case)")
        files = {entry.name for entry in _safe_entries(operator_dir)}
        if files != _OPERATOR_ALLOWED_FILES:
            _fail(
                "invalid_operator_source",
                operator_dir,
                "Operator directory must contain reference.py only",
            )
        ref_tree = _python_tree(operator_dir / "reference.py")
        try:
            _function(ref_tree, "forward", class_name="Model")
        except LookupError as exc:
            _fail("invalid_operator_source", operator_dir / "reference.py", str(exc))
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

        appearances = _require_subdir_entries(
            collection_dir / "operators", allowed_files=set(), code="invalid_collection"
        )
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
