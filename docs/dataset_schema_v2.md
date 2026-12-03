# Atrex-Bench Dataset Schema V2 (Operator + Collection)

This document defines the open-source Atrex-Bench V2 dataset contract. Machine-readable Draft 2020-12 JSON Schemas live under [`schemas/`](../schemas/) and are enforced by `python scripts/validate_dataset.py` (or `atrex-validate-dataset`).

## 1. Motivation & Layering

The legacy V1 layout placed all files for an operator in a single flat directory `data/<operator>/`, mixing shapes from different models, serving phases, parallelism layouts, and GPUs into one `shapes.json` and exposing concrete evaluation shapes directly to generation agents.

V2 separates reusable **Operator** semantics from deployment-scoped **Collection** workloads:

```text
data/
├── operators/
│   └── <operator_id>/
│       ├── reference.py        # Shared PyTorch Model(nn.Module)
│       └── input.py            # Optional shared _make_inputs(**kwargs) fallback
└── collections/
    └── <collection_id>/
        ├── collection.json     # Deployment manifest
        └── operators/
            └── <operator_id>/
                ├── input.py          # Collection-specific _make_inputs (or shared fallback)
                ├── shape_range.json  # Agent-visible shape domain & cross-field invariants
                ├── shape_cases.json  # Hidden concrete evaluation shapes
                ├── metadata.json     # Weight, sanitized engine origin, T_Prod, contracts
                ├── roofline.json     # Semantic W/Q and per-hardware SOL_time_ms
                └── solution.py       # Optional; omitted by default in open-source releases
```

## 2. Naming & Identity Rules

- **`operator_id`**: Must match `^[a-z][a-z0-9_]*$`, lower-snake-case. Encode semantic distinctions (such as primary precision or fused variant) in the ID when `reference.py` differs (e.g., `rms_norm_bf16`, `silu_and_mul_bf16`). Every operator in `data/operators/` must be referenced by at least one collection appearance (no unused orphans).
- **`collection_id`**: Must match `^[a-z0-9][a-z0-9_-]*$`. Recommended convention: `<model>_<hardware>_<precision>_<parallelism>_<stage>` (e.g., `qwen3_235b_h20_fp8_tp8_prefill`).
- **Canonical content ID**: `atrex_bench.dataset.collection_content_id(manifest)` computes a deterministic `collection-<12-hex>` content hash from canonical JSON (`canonical_json` / `canonical_sha256`) of a `collection.json` manifest.

## 3. File Contracts

### 3.1 `data/operators/<op>/reference.py` (Agent-Visible)
- Must define `class Model(nn.Module)` (or compatible class with `forward(...)`).
- Pure PyTorch semantics only — no third-party kernel library calls, no `__main__`, no upstream provenance comments, no internal URLs or paths.
- Single-tensor or `dict[str, Tensor]` return contract; if mutating inputs in place, declare mutated parameter names in `metadata.json -> benchmark_contract.mutates_inputs`.

### 3.2 `input.py` (Agent-Visible)
- Lives in `collections/<cid>/operators/<op>/input.py`; if absent there, the resolver automatically falls back to `data/operators/<op>/input.py`.
- Must define `def _make_inputs(**input_kwargs) -> dict[str, Tensor]` whose returned keys match `Model.forward` parameter names.
- Must not hardcode global RNG seeds; the evaluator seeds deterministically via `sha256(stage|shape_id|case_index)`.

### 3.3 `shape_range.json` (Agent-Visible — Schema: [`schemas/shape_range.schema.json`](../schemas/shape_range.schema.json))
Declares the legal input domain that a generated kernel must handle:
- `schema_version`: `"2.0"`
- `init_kwargs`: mapping of parameter name → value spec
- `input_kwargs`: mapping of parameter name → value spec
- Each value spec is one of:
  - Fixed scalar (`int`, `float`, `bool`, `str`, `null`)
  - Discrete set: `{"values": [...]}`
  - Numeric range: `{"min": ..., "max": ..., "step": ...}` (optional `"step"` / `"divisible_by"`)
  - Sequence spec: `{"type": "list", "length": ..., "element": ...}`
- `cross_field_invariants`: optional list of Python boolean expressions evaluated over merged `init_kwargs` + `input_kwargs` using a restricted safe AST evaluator (comparisons, boolean ops, arithmetic `+ - * // %`, `min`/`max`/`abs`/`len`/`sum`/`all`/`any`, attribute/indexing prohibited; arbitrary calls and imports are rejected).

### 3.4 `shape_cases.json` (Hidden from Generation Agents — Schema: [`schemas/shape_cases.schema.json`](../schemas/shape_cases.schema.json))
- Top-level JSON object keyed by shape ID strings (`"0"`, `"1"`, ...).
- Each entry has `init_kwargs` (`dict | null`) and `input_kwargs` (`dict`).
- Every case must satisfy `shape_range.json` (domain bounds and `cross_field_invariants`) and be unique across the file.
- **Anti-leak**: Never staged into generation workspaces and always deleted by `scripts/cleanup_for_generation.py`.

### 3.5 `collection.json` (Hidden — Schema: [`schemas/collection.schema.json`](../schemas/collection.schema.json))
Records the production deployment context:
- `schema_version`: `"2.0"`
- `collection_id`: must match directory name
- `display_name`, `description`
- `stage`: `"prefill" | "decode" | "mixed" | "training"`
- `hardware_profile_id`: must match a profile under `configs/hardware/*.yaml`
- `model`: `{family, name, variant?, quantization?}`
- `parallelism`: `{tp, pp?, ep?, dp?, cp?}`
- `serving_mode`: e.g. `"online_serving"`, `"pd_disaggregated"`, `"offline_batch"`
- `runtime`: `{engine, engine_version?, framework?, ...}`
- `traffic` & `coverage`: workload summary and `captured_kernel_time_ratio`

### 3.6 `metadata.json` (Hidden — Schema: [`schemas/metadata.schema.json`](../schemas/metadata.schema.json))
- `schema_version`: `"2.0"`
- `operator_id`, `display_name`, `description`, `operator_family`, `weight` (0–1)
- `origin` / `code`: **sanitized** upstream engine entrypoint (e.g., `engine: "vllm"`, `entrypoint: "vllm.model_executor.layers.layernorm.RMSNorm.forward_cuda"`). Private git URLs, internal clusters, IPs, and filesystem paths are rejected by the validator.
- `cases`: keyed by the exact same shape IDs as `shape_cases.json`, holding `dtype_compute`, optional `description`, and `production_performance` (`performance_us`, optional `hardware_key` or SKU-keyed map).
- `benchmark_contract` (optional): `correctness_tolerances`, `correctness_min_cases`, `mutates_inputs`, `scratch_inputs`, `input_device_policy`, `output_mask_method`.

### 3.7 `roofline.json` (Hidden — Schema: [`schemas/roofline.schema.json`](../schemas/roofline.schema.json))
- `shapes`: keyed by the exact same shape IDs as `shape_cases.json`.
- Each shape records `semantic_W_flops`, `semantic_Q_read_bytes`, `semantic_Q_write_bytes`, `SOL_time_ms` (map of hardware name → ms), and optional `bottleneck` (`"compute" | "memory" | "balanced" | "communication" | "no_compute"`).

### 3.8 Optional `solution.py` & Excluded `dag/`
- **`solution.py`**: Optional in V2 and **omitted by default** in open-source datasets. Public benchmarks describe the production engine entrypoint in `metadata.json` (`origin`) and record baseline latencies in `cases[id].production_performance`. If a dataset contributor includes `solution.py`, it must define `class Model` and stays hidden from generation agents.
- **`dag/`**: Internal two-block accuracy DAG drafts depend on private trace captures and are not part of the open-source V2 core schema.

## 4. Validation & CI Gate

Run the validator on any dataset directory:

```bash
python scripts/validate_dataset.py --data-dir data
# or installed CLI entrypoint:
atrex-validate-dataset --data-dir tests/fixtures/v2_dataset
```

Checks performed:
1. Directory structure and ID regexes (`operator_id`, `collection_id`).
2. Required files, shared `reference.py` / `input.py` resolution, and zero unused shared operators.
3. Strict schema conformance for `collection.json`, `shape_range.json`, `shape_cases.json`, `metadata.json`, and `roofline.json`.
4. Exact shape ID alignment across `shape_cases.json`, `metadata.json.cases`, and `roofline.json.shapes`, plus duplicate case rejection.
5. Every `shape_cases.json` entry satisfies `shape_range.json` ranges/sets and `cross_field_invariants`.
6. AST contract checks on `reference.py` (`class Model`, `forward` signature), `input.py` (`_make_inputs`), `benchmark_contract.mutates_inputs`, and optional `solution.py`.
7. Hardware profile existence check (`configs/hardware/*.yaml`) and private path/URL leak rejection (while permitting public `https://` artifact links).

## 5. Archiving Legacy V1 (`v0.1.0`)

Before merging the V2 refactor onto `alibaba/atrex-bench` `main`, create an immutable Git tag and GitHub Release at the final V1 commit (`1fa1f0d`, whose package version is `0.1.0`):

```bash
git tag -a v0.1.0 1fa1f0d -m "Atrex-Bench v0.1.0 (Legacy V1 30-operator flat layout archive)"
git push upstream v0.1.0
```
