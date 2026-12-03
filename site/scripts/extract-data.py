#!/usr/bin/env python3
"""Extract V2 (Operator + Collection) or legacy V1 benchmark data for the static site.

Pure Python stdlib only — runs directly in GitHub Pages CI without pip installs.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_raw_data_dir = Path(os.getenv("DATA_DIR", "data"))
DATA_DIR = _raw_data_dir if _raw_data_dir.is_absolute() else (REPO_ROOT / _raw_data_dir)
HARDWARE_DIR = REPO_ROOT / "configs" / "hardware"
_raw_output_path = os.getenv("OUTPUT_PATH")
OUTPUT_PATH = (
    Path(_raw_output_path)
    if _raw_output_path
    else (Path(__file__).resolve().parent.parent / "src" / "data" / "operators.json")
)
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

AI_THRESHOLD = 10.0

_DTYPE_PEAK_KEY = {
    "fp8_e4m3": "fp8_e4m3_tc",
    "fp8_e5m2": "fp8_e5m2_tc",
    "fp8": "fp8_e4m3_tc",
    "bf16": "bf16_tc",
    "bfloat16": "bf16_tc",
    "fp16": "fp16_tc",
    "float16": "fp16_tc",
    "fp32": "fp32_strict",
    "float32": "fp32_strict",
    "tf32": "fp32_tf32_tc",
    "fp64": "fp64_strict",
}


def _safe_read_text(path: Path, root: Path) -> str:
    if path.is_symlink():
        raise ValueError(f"Refusing to read symlinked dataset file: {path}")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Dataset file escapes {root}: {path}")
    return path.read_text(encoding="utf-8")


def _safe_id(name: str, field: str) -> str:
    cleaned = name.strip()
    if not cleaned or cleaned in {".", ".."} or not _SAFE_SEGMENT_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid {field} identifier: {name!r}")
    return cleaned


def _round_us(val: float) -> float:
    return round(val, 4) if val < 1.0 else round(val, 2)


def parse_hardware_yaml(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    result: dict[str, Any] = {
        "name": "",
        "stem": path.stem,
        "p_peak": {},
        "b_peak_hbm": 0,
        "launch_overhead_us": None,
    }
    section = ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#") or not stripped:
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent == 0:
            key = stripped.split(":", 1)[0].strip() if ":" in stripped else ""
            section = key
            continue
        if section == "hardware" and stripped.startswith("name:") and ":" in stripped:
            result["name"] = stripped.split(":", 1)[1].strip().strip('"').strip("'")
        elif section == "hardware" and stripped.startswith("launch_overhead_s") and ":" in stripped:
            val = stripped.split(":", 1)[1].strip().split("#")[0].strip()
            if val and val != "null":
                try:
                    result["launch_overhead_us"] = float(val) * 1e6
                except ValueError:
                    pass
        elif section == "p_peak" and ":" in stripped:
            key = stripped.split(":", 1)[0].strip()
            val = stripped.split(":", 1)[1].strip().split("#")[0].strip()
            try:
                result["p_peak"][key] = int(float(val))
            except ValueError:
                pass
        elif section == "b_peak" and stripped.startswith("hbm:") and ":" in stripped:
            val = stripped.split(":", 1)[1].strip().split("#")[0].strip()
            try:
                result["b_peak_hbm"] = int(float(val))
            except ValueError:
                pass
    return result


def _norm_token(value: str) -> str:
    return "".join(ch for ch in value.lower() if ch.isalnum())


def _match_hw_name(alias: str, hardware_names: list[str]) -> str | None:
    if alias in hardware_names:
        return alias
    alias_norm = _norm_token(alias)
    if not alias_norm:
        return None
    for name in hardware_names:
        name_norm = _norm_token(name)
        last_tok = _norm_token(name.split()[-1]) if name.split() else name_norm
        if alias_norm in {name_norm, last_tok}:
            return name
    return None


def _compute_sol_us(
    w_dict: dict[str, Any],
    total_q: int,
    hw_cfg: dict[str, Any],
) -> float | None:
    b_peak = hw_cfg.get("b_peak_hbm") or 0
    if b_peak <= 0:
        return None
    t_mem_s = total_q / b_peak if total_q > 0 else 0.0
    t_comp_s = 0.0
    p_peak = hw_cfg.get("p_peak") or {}
    for dtype, flops in w_dict.items():
        if isinstance(flops, bool) or not isinstance(flops, (int, float)) or flops <= 0:
            continue
        peak_key = _DTYPE_PEAK_KEY.get(str(dtype).lower())
        peak = p_peak.get(peak_key) if peak_key else None
        if not peak:
            return None
        t_comp_s += float(flops) / float(peak)
    sol_s = max(t_comp_s, t_mem_s)
    floor_us = hw_cfg.get("launch_overhead_us")
    sol_us = sol_s * 1e6
    if isinstance(floor_us, (int, float)) and floor_us > 0:
        sol_us = max(sol_us, float(floor_us))
    return _round_us(sol_us)


def _resolve_dtype_from_metadata(metadata: dict[str, Any]) -> str:
    top_dtype = metadata.get("dtype")
    if isinstance(top_dtype, str) and top_dtype.strip():
        return top_dtype.strip()
    cases = metadata.get("cases")
    if isinstance(cases, dict):
        dtypes = sorted(
            {
                str(row["dtype_compute"]).strip()
                for row in cases.values()
                if isinstance(row, dict)
                and isinstance(row.get("dtype_compute"), str)
                and row["dtype_compute"].strip()
            }
        )
        if len(dtypes) == 1:
            return dtypes[0]
        if dtypes:
            return "+".join(dtypes)
    return "unknown"


def _extract_prod_perf(
    cases_meta: dict[str, Any],
    hardware_names: list[str],
    default_hw_id: str | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, float]], set[str]]:
    """Extract SKU-keyed production performance summaries and per-shape latency maps."""
    prod_by_sku: dict[str, dict[str, dict[str, Any]]] = {}
    for sid, shape_meta in cases_meta.items():
        if not isinstance(shape_meta, dict):
            continue
        perf_raw = shape_meta.get("production_performance")
        if not isinstance(perf_raw, dict):
            continue
        if "performance_us" in perf_raw:
            t_us = perf_raw.get("performance_us")
            if not isinstance(t_us, bool) and isinstance(t_us, (int, float)) and t_us > 0:
                raw_hw = perf_raw.get("hardware_key") or default_hw_id or ""
                sku = _match_hw_name(str(raw_hw), hardware_names) or str(raw_hw) or "default"
                prod_by_sku.setdefault(sku, {})[sid] = perf_raw
        else:
            for raw_sku, perf in perf_raw.items():
                t_val = perf.get("performance_us") if isinstance(perf, dict) else None
                if (
                    isinstance(perf, dict)
                    and not isinstance(t_val, bool)
                    and isinstance(t_val, (int, float))
                    and t_val > 0
                ):
                    sku = _match_hw_name(str(raw_sku), hardware_names) or str(raw_sku)
                    prod_by_sku.setdefault(sku, {})[sid] = perf

    prod_summary: dict[str, dict[str, Any]] = {}
    prod_shapes: dict[str, dict[str, float]] = {}
    measured_sids: set[str] = set()
    for sku, perf_map in prod_by_sku.items():
        times: list[float] = []
        shapes_us: dict[str, float] = {}
        fw_set: set[str] = set()
        for sid, row in perf_map.items():
            t = row.get("performance_us")
            if not isinstance(t, (int, float)):
                continue
            times.append(float(t))
            shapes_us[sid] = round(float(t), 1)
            measured_sids.add(sid)
            fw = row.get("framework") or row.get("engine") or ""
            if isinstance(fw, str) and fw:
                fw_set.add(fw)
        if not times:
            continue
        times_sorted = sorted(times)
        prod_summary[sku] = {
            "shapes_measured": len(times),
            "median_us": round(times_sorted[len(times_sorted) // 2], 1),
            "min_us": round(times_sorted[0], 1),
            "max_us": round(times_sorted[-1], 1),
            "framework": sorted(fw_set)[0] if fw_set else "",
        }
        prod_shapes[sku] = shapes_us
    return prod_summary, prod_shapes, measured_sids


def _extract_roofline(
    roofline_path: Path,
    shapes: dict[str, Any],
    cases_meta: dict[str, Any],
    hardware_configs: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]]]:
    roofline_summary = None
    roofline_shapes: dict[str, dict[str, Any]] = {}
    if not roofline_path.is_file():
        return roofline_summary, roofline_shapes
    if roofline_path.is_symlink():
        raise ValueError(f"Refusing symlinked roofline file: {roofline_path}")

    roofline = json.loads(roofline_path.read_text(encoding="utf-8"))
    roof_shapes = roofline.get("shapes", {})
    if not isinstance(roof_shapes, dict) or not roof_shapes:
        return roofline_summary, roofline_shapes

    hw_names = sorted(hardware_configs.keys())
    ais: list[float] = []
    all_hw_names: set[str] = set()
    for sid, sd in roof_shapes.items():
        if not isinstance(sd, dict):
            continue
        w_dict = sd.get("semantic_W_flops") or {}
        if not isinstance(w_dict, dict):
            w_dict = {}
        total_w = int(sum(v for v in w_dict.values() if isinstance(v, (int, float))))
        q_r = sd.get("semantic_Q_read_bytes") or 0
        q_w = sd.get("semantic_Q_write_bytes") or 0
        total_q = int(q_r) + int(q_w)
        ai = total_w / total_q if total_q > 0 else 0.0
        ais.append(ai)

        saved_sol = sd.get("SOL_time_ms") or {}
        sol_us_map: dict[str, float] = {}
        if isinstance(saved_sol, dict):
            for k, v in saved_sol.items():
                if not isinstance(v, bool) and isinstance(v, (int, float)) and v >= 0:
                    mapped = _match_hw_name(str(k), hw_names) or str(k)
                    sol_us_map[mapped] = _round_us(float(v) * 1000.0)
        # Fill missing hardware SKUs dynamically from W/Q so Hardware View stays complete.
        for hw_name, hw_cfg in hardware_configs.items():
            if hw_name not in sol_us_map and (total_w > 0 or total_q > 0):
                computed = _compute_sol_us(w_dict, total_q, hw_cfg)
                if computed is not None:
                    sol_us_map[hw_name] = computed
        all_hw_names.update(sol_us_map.keys())

        desc = ""
        shape_meta = cases_meta.get(sid, {})
        if isinstance(shape_meta, dict):
            desc = str(shape_meta.get("description") or shape_meta.get("label") or "")
        if not desc and isinstance(shapes.get(sid), dict):
            desc = str(shapes[sid].get("description") or "")
        roofline_shapes[sid] = {
            "W_flops": total_w,
            "Q_bytes": total_q,
            "ai": round(ai, 2),
            "SOL_time_ms": sol_us_map,  # historical key name; values are in microseconds
            "description": desc,
        }

    if ais:
        median_ai = sorted(ais)[len(ais) // 2]
        if median_ai < 0.01:
            regime = "indexing/structural"
        elif median_ai > AI_THRESHOLD:
            regime = "compute-bound"
        else:
            regime = "memory-bound"
        roofline_summary = {
            "median_ai": round(median_ai, 2),
            "regime": regime,
            "hardware_targets": sorted(all_hw_names),
        }
    return roofline_summary, roofline_shapes


def _sort_shape_ids(ids: list[str]) -> list[str]:
    def key_fn(sid: str) -> tuple[int, int | str]:
        try:
            return (0, int(sid))
        except ValueError:
            return (1, sid)

    return sorted(ids, key=key_fn)


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[len(s) // 2]


def _extract_v2(
    hardware_configs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    hw_names = sorted(hardware_configs.keys())
    operators_dir = DATA_DIR / "operators"
    collections_dir = DATA_DIR / "collections"

    collections_out: list[dict[str, Any]] = []
    appearances_out: list[dict[str, Any]] = []
    shared_ops_map: dict[str, dict[str, Any]] = {}

    total_shapes = 0
    total_prod_perf_shapes = 0
    total_traffic_samples = 0

    data_root_resolved = DATA_DIR.resolve()
    # Pre-seed shared operators from data/operators/<op_id>/reference.py
    if operators_dir.is_dir():
        for op_dir in sorted(operators_dir.iterdir()):
            if op_dir.is_symlink() or not op_dir.is_dir():
                continue
            ref_path = op_dir / "reference.py"
            if not ref_path.is_file():
                continue
            safe_op_id = _safe_id(op_dir.name, "operator_id")
            shared_input_path = op_dir / "input.py"
            shared_ops_map[safe_op_id] = {
                "id": safe_op_id,
                "name": safe_op_id,
                "display_name": safe_op_id,
                "description": "",
                "operator_family": "",
                "dtype": "",
                "framework": "",
                "stages": [],
                "phase": "",
                "collections_count": 0,
                "collection_ids": [],
                "shapes": 0,
                "importance": 0.0,
                "reference_code": _safe_read_text(ref_path, data_root_resolved),
                "input_code": (
                    _safe_read_text(shared_input_path, data_root_resolved)
                    if shared_input_path.is_file()
                    else ""
                ),
                "roofline": None,
                "roofline_shapes": {},
                "production_perf": {},
                "production_shapes": {},
                "shape_details": {},
                "appearances": [],
            }

    if collections_dir.is_dir():
        for col_dir in sorted(collections_dir.iterdir()):
            if col_dir.is_symlink() or not col_dir.is_dir():
                continue
            manifest_path = col_dir / "collection.json"
            if not manifest_path.is_file():
                continue
            manifest = json.loads(_safe_read_text(manifest_path, data_root_resolved))
            col_id = _safe_id(col_dir.name, "collection_id")
            deployment = (
                manifest.get("deployment")
                if isinstance(manifest.get("deployment"), dict)
                else manifest
            )
            col_hw_raw = str(
                deployment.get("hardware_profile_id")
                or manifest.get("hardware_profile_id")
                or ""
            )
            col_hw = _match_hw_name(col_hw_raw, hw_names) or col_hw_raw
            stage = str(manifest.get("stage") or "unknown")
            traffic = manifest.get("traffic") if isinstance(manifest.get("traffic"), dict) else {}
            sample_count = traffic.get("sample_count")
            if isinstance(sample_count, int) and not isinstance(sample_count, bool):
                total_traffic_samples += sample_count

            raw_model = (
                deployment.get("model")
                if isinstance(deployment.get("model"), dict)
                else (manifest.get("model") if isinstance(manifest.get("model"), dict) else {})
            )
            norm_model = {
                **raw_model,
                "name": str(raw_model.get("name") or raw_model.get("id") or ""),
                "quantization": str(
                    raw_model.get("quantization")
                    or raw_model.get("weight_quantization")
                    or raw_model.get("runtime_dtype")
                    or ""
                ),
            }
            raw_runtime = (
                deployment.get("runtime")
                if isinstance(deployment.get("runtime"), dict)
                else (manifest.get("runtime") if isinstance(manifest.get("runtime"), dict) else {})
            )
            norm_runtime = {
                **raw_runtime,
                "engine": str(raw_runtime.get("engine") or raw_runtime.get("framework") or ""),
                "engine_version": str(
                    raw_runtime.get("engine_version") or raw_runtime.get("version") or ""
                ),
            }
            raw_parallelism = (
                deployment.get("parallelism")
                if isinstance(deployment.get("parallelism"), dict)
                else (
                    manifest.get("parallelism")
                    if isinstance(manifest.get("parallelism"), dict)
                    else {}
                )
            )
            serving_mode = str(
                deployment.get("serving_mode") or manifest.get("serving_mode") or ""
            )
            accelerator_count = deployment.get("accelerator_count")
            col_display_name = str(
                manifest.get("display_name")
                or (
                    f"{norm_model['name']} ({stage})"
                    if norm_model["name"]
                    else col_id
                )
            )

            col_ops_dir = col_dir / "operators"
            col_op_entries: list[dict[str, Any]] = []
            col_shape_count = 0

            if col_ops_dir.is_dir() and not col_ops_dir.is_symlink():
                for app_dir in sorted(col_ops_dir.iterdir()):
                    if app_dir.is_symlink() or not app_dir.is_dir():
                        continue
                    metadata_path = app_dir / "metadata.json"
                    shape_cases_path = app_dir / "shape_cases.json"
                    shape_range_path = app_dir / "shape_range.json"
                    roofline_path = app_dir / "roofline.json"
                    if not metadata_path.is_file() or not shape_cases_path.is_file():
                        continue

                    op_id = _safe_id(app_dir.name, "operator_id")
                    metadata = json.loads(_safe_read_text(metadata_path, data_root_resolved))
                    shape_cases = json.loads(_safe_read_text(shape_cases_path, data_root_resolved))
                    shape_range = (
                        json.loads(_safe_read_text(shape_range_path, data_root_resolved))
                        if shape_range_path.is_file()
                        else None
                    )
                    cases_meta = (
                        metadata.get("cases")
                        if isinstance(metadata.get("cases"), dict)
                        else {}
                    )
                    dtype = _resolve_dtype_from_metadata(metadata)
                    scoring = (
                        metadata.get("scoring")
                        if isinstance(metadata.get("scoring"), dict)
                        else {}
                    )
                    raw_weight = scoring.get("operator_weight")
                    if raw_weight is None:
                        raw_weight = metadata.get("weight")
                    weight = (
                        float(raw_weight)
                        if isinstance(raw_weight, (int, float))
                        and not isinstance(raw_weight, bool)
                        else 0.0
                    )
                    family = str(metadata.get("operator_family") or "other")
                    display_name = str(metadata.get("display_name") or op_id)
                    description = str(metadata.get("description") or "")
                    origin = (
                        metadata.get("origin")
                        if isinstance(metadata.get("origin"), dict)
                        else {}
                    )
                    engine = str(
                        origin.get("framework")
                        or origin.get("engine")
                        or norm_runtime["engine"]
                        or "unknown"
                    )
                    orig_mod = str(origin.get("module") or "").strip()
                    orig_sym = str(origin.get("symbol") or "").strip()
                    if origin.get("entrypoint"):
                        entrypoint = str(origin["entrypoint"])
                    elif orig_mod and orig_sym:
                        entrypoint = f"{orig_mod}.{orig_sym}"
                    else:
                        entrypoint = orig_sym or orig_mod

                    if roofline_path.is_symlink():
                        raise ValueError(f"Refusing symlinked roofline.json: {roofline_path}")
                    roofline_summary, roofline_shapes = _extract_roofline(
                        roofline_path, shape_cases, cases_meta, hardware_configs
                    )
                    prod_summary, prod_shapes, measured_sids = _extract_prod_perf(
                        cases_meta, hw_names, default_hw_id=col_hw
                    )

                    num_shapes = len(shape_cases)
                    col_shape_count += num_shapes
                    total_shapes += num_shapes
                    total_prod_perf_shapes += len(measured_sids)

                    local_input = app_dir / "input.py"
                    shared_input = operators_dir / op_id / "input.py"
                    if local_input.is_file():
                        input_code = _safe_read_text(local_input, data_root_resolved)
                        input_source = "collection"
                    elif shared_input.is_file():
                        input_code = _safe_read_text(shared_input, data_root_resolved)
                        input_source = "shared"
                    else:
                        input_code = ""
                        input_source = "missing"

                    shape_details: dict[str, dict[str, Any]] = {}
                    for sid in _sort_shape_ids(list(shape_cases.keys())):
                        skw = shape_cases[sid]
                        cmeta = cases_meta.get(sid, {}) if isinstance(cases_meta, dict) else {}
                        entry: dict[str, Any] = {
                            "description": (
                                str(cmeta.get("description") or cmeta.get("label") or "")
                                if isinstance(cmeta, dict)
                                else ""
                            ),
                            "dtype_compute": (
                                str(cmeta.get("dtype_compute") or dtype)
                                if isinstance(cmeta, dict)
                                else dtype
                            ),
                            "init_kwargs": skw.get("init_kwargs") or {},
                            "input_kwargs": skw.get("input_kwargs") or {},
                        }
                        rs = roofline_shapes.get(sid)
                        if rs:
                            entry["W_flops"] = rs["W_flops"]
                            entry["Q_bytes"] = rs["Q_bytes"]
                            entry["ai"] = rs["ai"]
                            entry["SOL_time_ms"] = rs["SOL_time_ms"]
                        prod_us_by_sku = {
                            sku: sku_shapes[sid]
                            for sku, sku_shapes in prod_shapes.items()
                            if sid in sku_shapes
                        }
                        entry["prod_us"] = prod_us_by_sku or None
                        shape_details[sid] = entry

                    # Median SOL/T_Prod on the collection's own hardware for summary cards
                    sol_vals = [
                        rs["SOL_time_ms"][col_hw]
                        for rs in roofline_shapes.values()
                        if col_hw in rs.get("SOL_time_ms", {})
                    ]
                    median_sol_us = _median(sol_vals)
                    median_tprod_us = (
                        prod_summary[col_hw]["median_us"]
                        if col_hw in prod_summary
                        else None
                    )

                    appearance_id = f"{col_id}/{op_id}"
                    appearance_record = {
                        "appearance_id": appearance_id,
                        "collection_id": col_id,
                        "collection_name": col_display_name,
                        "operator_id": op_id,
                        "display_name": display_name,
                        "description": description,
                        "operator_family": family,
                        "stage": stage,
                        "hardware_profile_id": col_hw,
                        "dtype": dtype,
                        "framework": engine,
                        "entrypoint": entrypoint,
                        "origin": origin,
                        "weight": round(weight, 6),
                        "shapes": num_shapes,
                        "input_code": input_code,
                        "input_source": input_source,
                        "shape_range": shape_range,
                        "roofline": roofline_summary,
                        "roofline_shapes": roofline_shapes,
                        "production_perf": prod_summary,
                        "production_shapes": prod_shapes,
                        "shape_details": shape_details,
                    }
                    appearances_out.append(appearance_record)

                    col_op_entries.append(
                        {
                            "operator_id": op_id,
                            "display_name": display_name,
                            "operator_family": family,
                            "dtype": dtype,
                            "framework": engine,
                            "entrypoint": entrypoint,
                            "weight": round(weight, 6),
                            "shape_count": num_shapes,
                            "regime": (
                                roofline_summary["regime"] if roofline_summary else None
                            ),
                            "median_ai": (
                                roofline_summary["median_ai"] if roofline_summary else None
                            ),
                            "median_sol_us": median_sol_us,
                            "median_tprod_us": median_tprod_us,
                        }
                    )

                    # Attach to shared operator bucket
                    op_bucket = shared_ops_map.setdefault(
                        op_id,
                        {
                            "id": op_id,
                            "name": op_id,
                            "display_name": display_name,
                            "description": description,
                            "operator_family": family,
                            "dtype": dtype,
                            "framework": engine,
                            "stages": [],
                            "phase": "",
                            "collections_count": 0,
                            "collection_ids": [],
                            "shapes": 0,
                            "importance": 0.0,
                            "reference_code": "",
                            "input_code": input_code,
                            "roofline": None,
                            "roofline_shapes": {},
                            "production_perf": {},
                            "production_shapes": {},
                            "shape_details": {},
                            "appearances": [],
                        },
                    )
                    if op_bucket["display_name"] == op_id and display_name:
                        op_bucket["display_name"] = display_name
                    if not op_bucket["description"] and description:
                        op_bucket["description"] = description
                    if not op_bucket["operator_family"] and family:
                        op_bucket["operator_family"] = family
                    if not op_bucket["dtype"] and dtype:
                        op_bucket["dtype"] = dtype
                    if not op_bucket["framework"] and engine:
                        op_bucket["framework"] = engine
                    if stage not in op_bucket["stages"]:
                        op_bucket["stages"].append(stage)
                    if col_id not in op_bucket["collection_ids"]:
                        op_bucket["collection_ids"].append(col_id)
                    op_bucket["collections_count"] = len(op_bucket["collection_ids"])
                    op_bucket["shapes"] += num_shapes
                    op_bucket["importance"] = max(op_bucket["importance"], round(weight, 6))
                    op_bucket["appearances"].append(appearance_record)

            col_op_entries.sort(key=lambda item: (-item["weight"], item["operator_id"]))
            collections_out.append(
                {
                    "id": col_id,
                    "display_name": col_display_name,
                    "description": str(manifest.get("description") or ""),
                    "schema_version": str(manifest.get("schema_version") or "atrex.collection.v2"),
                    "stage": stage,
                    "hardware_profile_id": col_hw,
                    "accelerator_count": accelerator_count,
                    "serving_mode": serving_mode,
                    "model": norm_model,
                    "parallelism": raw_parallelism,
                    "runtime": norm_runtime,
                    "traffic": traffic,
                    "coverage": manifest.get("coverage") or {},
                    "operator_count": len(col_op_entries),
                    "shape_count": col_shape_count,
                    "operators": col_op_entries,
                }
            )

    # Finalize shared operator summaries
    operators_out: list[dict[str, Any]] = []
    for op_id in sorted(shared_ops_map):
        op = shared_ops_map[op_id]
        op["stages"] = sorted(op["stages"])
        op["phase"] = "/".join(op["stages"])
        # Pick primary roofline summary from appearances (median across all shapes)
        all_ais: list[float] = []
        all_hws: set[str] = set()
        for app in op["appearances"]:
            for sid, rs in app["roofline_shapes"].items():
                all_ais.append(float(rs["ai"]))
                all_hws.update(rs.get("SOL_time_ms", {}).keys())
                op["roofline_shapes"][f"{app['collection_id']}::{sid}"] = rs
            for sku, sku_shapes in app["production_shapes"].items():
                target = op["production_shapes"].setdefault(sku, {})
                for sid, t_us in sku_shapes.items():
                    target[f"{app['collection_id']}::{sid}"] = t_us
        if all_ais:
            med_ai = sorted(all_ais)[len(all_ais) // 2]
            regime = (
                "indexing/structural"
                if med_ai < 0.01
                else "compute-bound"
                if med_ai > AI_THRESHOLD
                else "memory-bound"
            )
            op["roofline"] = {
                "median_ai": round(med_ai, 2),
                "regime": regime,
                "hardware_targets": sorted(all_hws),
            }
        # Summarize production_perf across appearances per SKU
        for sku, sku_map in op["production_shapes"].items():
            vals = sorted(sku_map.values())
            if vals:
                op["production_perf"][sku] = {
                    "shapes_measured": len(vals),
                    "median_us": round(vals[len(vals) // 2], 1),
                    "min_us": round(vals[0], 1),
                    "max_us": round(vals[-1], 1),
                    "framework": op["framework"],
                }
        if op["appearances"] and not op["input_code"]:
            op["input_code"] = op["appearances"][0]["input_code"]
        operators_out.append(op)

    operators_out.sort(key=lambda x: (-x["importance"], x["name"]))
    appearances_out.sort(key=lambda x: (x["collection_id"], -x["weight"], x["operator_id"]))

    return {
        "schema_version": "v2",
        "stats": {
            "collections": len(collections_out),
            "operators": len(operators_out),
            "appearances": len(appearances_out),
            "shapes": total_shapes,
            "dsls": 4,
            "hardware": len(hardware_configs),
            "prod_perf_shapes": total_prod_perf_shapes,
            "traces_profiled": total_traffic_samples,
        },
        "collections": collections_out,
        "operators": operators_out,
        "appearances": appearances_out,
    }


def _extract_v1(
    hardware_configs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    importance_path = DATA_DIR / "operator_importance.json"
    importance_data = (
        json.loads(importance_path.read_text(encoding="utf-8"))
        if importance_path.is_file()
        else {}
    )
    importance_ops = importance_data.get("operators", {})
    hw_names = sorted(hardware_configs.keys())

    operators: list[dict[str, Any]] = []
    appearances: list[dict[str, Any]] = []
    total_shapes = 0
    total_prod_perf_shapes = 0

    data_root_resolved = DATA_DIR.resolve()
    for op_dir in sorted(DATA_DIR.iterdir()):
        if op_dir.is_symlink() or not op_dir.is_dir():
            continue
        metadata_path = op_dir / "metadata.json"
        shapes_path = op_dir / "shapes.json"
        roofline_path = op_dir / "roofline.json"
        if not metadata_path.is_file() or not shapes_path.is_file():
            continue

        metadata = json.loads(_safe_read_text(metadata_path, data_root_resolved))
        shapes = json.loads(_safe_read_text(shapes_path, data_root_resolved))
        metadata_shapes = metadata.get("shapes", {})
        if not isinstance(metadata_shapes, dict):
            metadata_shapes = {}
        num_shapes = len(shapes)
        total_shapes += num_shapes

        imp_info = importance_ops.get(op_dir.name, {})
        origin = metadata.get("origin", {})
        framework = str(origin.get("framework", "unknown")).split("/")[0]
        if roofline_path.is_symlink():
            raise ValueError(f"Refusing symlinked roofline.json: {roofline_path}")
        roofline_summary, roofline_shapes = _extract_roofline(
            roofline_path, shapes, metadata_shapes, hardware_configs
        )
        prod_summary, prod_shapes, measured_sids = _extract_prod_perf(
            metadata_shapes, hw_names
        )
        total_prod_perf_shapes += len(measured_sids)

        ref_path = op_dir / "reference.py"
        inp_path = op_dir / "input.py"
        reference_code = (
            _safe_read_text(ref_path, data_root_resolved) if ref_path.is_file() else ""
        )
        input_code = _safe_read_text(inp_path, data_root_resolved) if inp_path.is_file() else ""

        shape_details: dict[str, dict[str, Any]] = {}
        for sid in _sort_shape_ids(list(shapes.keys())):
            skw = shapes[sid]
            shape_meta = metadata_shapes.get(sid, {})
            entry: dict[str, Any] = {
                "description": (
                    shape_meta.get("description", "") if isinstance(shape_meta, dict) else ""
                ),
                "init_kwargs": skw.get("init_kwargs") or {},
                "input_kwargs": skw.get("input_kwargs") or {},
            }
            rs = roofline_shapes.get(sid)
            if rs:
                entry["W_flops"] = rs["W_flops"]
                entry["Q_bytes"] = rs["Q_bytes"]
                entry["ai"] = rs["ai"]
                entry["SOL_time_ms"] = rs["SOL_time_ms"]
            prod_us_by_sku = {
                sku: sku_shapes[sid]
                for sku, sku_shapes in prod_shapes.items()
                if sid in sku_shapes
            }
            entry["prod_us"] = prod_us_by_sku or None
            shape_details[sid] = entry

        op_id = _safe_id(str(metadata.get("id") or op_dir.name), "operator_id")
        weight = round(float(imp_info.get("importance_score", 0.0)), 6)
        app_record = {
            "appearance_id": op_dir.name,
            "collection_id": "",
            "collection_name": "Legacy V1",
            "operator_id": op_id,
            "display_name": op_dir.name,
            "description": "",
            "operator_family": "legacy",
            "stage": str(imp_info.get("phase") or ""),
            "hardware_profile_id": "",
            "dtype": str(metadata.get("dtype") or ""),
            "framework": framework,
            "entrypoint": str(origin.get("symbol") or ""),
            "origin": origin,
            "weight": weight,
            "shapes": num_shapes,
            "input_code": input_code,
            "input_source": "collection",
            "shape_range": None,
            "roofline": roofline_summary,
            "roofline_shapes": roofline_shapes,
            "production_perf": prod_summary,
            "production_shapes": prod_shapes,
            "shape_details": shape_details,
        }
        appearances.append(app_record)
        operators.append(
            {
                "name": op_dir.name,
                "id": op_id,
                "display_name": op_dir.name,
                "description": "",
                "operator_family": "legacy",
                "dtype": str(metadata.get("dtype") or ""),
                "framework": framework,
                "stages": [str(imp_info.get("phase") or "")] if imp_info.get("phase") else [],
                "phase": str(imp_info.get("phase") or ""),
                "collections_count": 0,
                "collection_ids": [],
                "shapes": num_shapes,
                "importance": weight,
                "roofline": roofline_summary,
                "roofline_shapes": roofline_shapes,
                "production_perf": prod_summary,
                "production_shapes": prod_shapes,
                "reference_code": reference_code,
                "input_code": input_code,
                "shape_details": shape_details,
                "appearances": [app_record],
            }
        )

    operators.sort(key=lambda x: x["importance"], reverse=True)
    return {
        "schema_version": "v1",
        "stats": {
            "collections": 0,
            "operators": len(operators),
            "appearances": len(appearances),
            "shapes": total_shapes,
            "dsls": 4,
            "hardware": len(hardware_configs),
            "prod_perf_shapes": total_prod_perf_shapes,
            "traces_profiled": importance_data.get("metadata", {}).get("num_profiles", 0),
        },
        "collections": [],
        "operators": operators,
        "appearances": appearances,
    }


def main() -> None:
    hardware_configs: dict[str, dict[str, Any]] = {}
    if HARDWARE_DIR.is_dir():
        for yaml_file in sorted(HARDWARE_DIR.glob("*.yaml")):
            hw = parse_hardware_yaml(yaml_file)
            if hw["name"]:
                cfg: dict[str, Any] = {
                    "p_peak": hw["p_peak"],
                    "b_peak_hbm": hw["b_peak_hbm"],
                }
                if hw["launch_overhead_us"] is not None:
                    cfg["launch_overhead_us"] = hw["launch_overhead_us"]
                hardware_configs[hw["name"]] = cfg

    is_v2 = (DATA_DIR / "collections").is_dir() or (DATA_DIR / "operators").is_dir()
    extracted = _extract_v2(hardware_configs) if is_v2 else _extract_v1(hardware_configs)

    hw_summary: dict[str, dict[str, Any]] = {}
    for name, cfg in hardware_configs.items():
        p = cfg["p_peak"]
        spec: dict[str, Any] = {
            "bf16_tflops": round(p.get("bf16_tc", 0) / 1e12, 1),
            "fp8_tflops": round(p.get("fp8_e4m3_tc", 0) / 1e12, 1)
            if p.get("fp8_e4m3_tc")
            else None,
            "bw_tb_s": round(cfg["b_peak_hbm"] / 1e12, 1),
        }
        if cfg.get("launch_overhead_us") is not None:
            spec["launch_overhead_us"] = round(cfg["launch_overhead_us"], 2)
        hw_summary[name] = spec

    result = {
        **extracted,
        "hardware": sorted(hardware_configs.keys()),
        "hardware_specs": hw_summary,
        "dsl_targets": ["Triton", "Gluon", "FlyDSL", "CuteDSL"],
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    stats = result["stats"]
    print(
        f"Wrote schema={result['schema_version']} "
        f"({stats['collections']} collections, {stats['operators']} operators, "
        f"{stats['appearances']} appearances, {stats['shapes']} shapes) to {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
