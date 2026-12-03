# Atrex-Bench Dataset Schema V2 (Operator + Collection)

This document defines the open-source Atrex-Bench V2 dataset contract. Machine-readable Draft 2020-12 JSON Schemas live under [`schemas/`](../schemas/) and are enforced by `python scripts/validate_dataset.py` (or `atrex-validate-dataset`).

## 1. Motivation & Layering

The legacy V1 layout placed all files for an operator in a single flat directory `data/<operator>/`, mixing shapes from different models, serving phases, parallelism layouts, and GPUs into one `shapes.json` and exposing concrete evaluation shapes directly to generation agents.

V2 separates reusable **Operator** semantics from deployment-scoped **Collection** workloads:

![V2 Operator + Collection architecture, anti-leak boundary, and failure paths](diagrams/v2-architecture-and-isolation.png)

*(Editable Graphviz source: [`docs/diagrams/v2-architecture-and-isolation.dot`](diagrams/v2-architecture-and-isolation.dot).)*

```text
data/
├── operators/
│   └── <operator_id>/
│       └── reference.py        # Shared PyTorch Model(nn.Module)
└── collections/
    └── <collection_id>/
        ├── collection.json     # Deployment manifest
        └── operators/
            └── <operator_id>/
                ├── input.py          # Collection-scoped _make_inputs(**kwargs)
                ├── shape_range.json  # Agent-visible shape domain & cross-field invariants
                ├── shape_cases.json  # Hidden concrete evaluation shapes
                ├── metadata.json     # Weight, sanitized engine origin, T_Prod, contracts
                ├── roofline.json     # Semantic W/Q and per-hardware SOL_time_ms
                └── solution.py       # Optional; omitted by default in open-source releases
```

## 2. Naming & Identity Rules

- **`operator_id`**: Must match `^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$` (lower-snake-case, no leading digits or consecutive underscores). Encode semantic distinctions (such as primary precision or fused variant) in the ID when `reference.py` differs (e.g., `rms_norm_bf16`, `silu_and_mul_bf16`). Every operator in `data/operators/` must be referenced by at least one collection appearance (no unused orphans).
- **`collection_id`**: Must match `^[a-z0-9]+(?:_[a-z0-9]+)+$` (underscore-separated segments, at least two segments; legacy `collection-<12-hex>` directory names are rejected in favor of descriptive IDs). Recommended convention: `<model>_<hardware>_<precision>_<parallelism>_<stage>` (e.g., `demo_llm_h20_bf16_tp2_prefill`).
- **`shape_id`**: Keys in `shape_cases.json`, `metadata.json -> cases`, and `roofline.json -> shapes` must match `^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`.
  - **Downstream compatibility note**: While the V2 schema allows nonnumeric string IDs (such as `"decode-1"`), some downstream request validators and gateways require shape keys and selected `shape_ids` to parse as non-negative integers. Use numeric string IDs (`"0"`, `"1"`, ...) when targeting integer-keyed downstream systems, or apply a deterministic sorted-ID mapping before forwarding requests.
- **Canonical content ID**: `atrex_bench.dataset.collection_content_id(manifest)` computes a deterministic `collection-<12-hex>` content hash from canonical JSON (`canonical_json` / `canonical_sha256`) of a `collection.json` manifest.

## 3. File Contracts

### 3.1 `data/operators/<op>/reference.py` (Agent-Visible)
- Must define `class Model(nn.Module)` (or compatible class with `forward(...)`).
- Pure PyTorch semantics only — no third-party kernel library calls, no `__main__`, no upstream provenance comments, no internal URLs or paths.
- Single-tensor or `dict[str, Tensor]` return contract; if mutating inputs in place, declare mutated parameter names in `metadata.json -> benchmark_contract.mutates_inputs`.

### 3.2 `collections/<cid>/operators/<op>/input.py` (Agent-Visible)
- Required in every collection operator appearance (`data/operators/<op>/` contains `reference.py` only, keeping input construction strictly co-located with its collection's `shape_range.json` and `shape_cases.json`).
- Must define `def _make_inputs(**input_kwargs) -> dict[str, Tensor]` whose returned keys satisfy `Model.forward`'s required parameters and remain a subset of `Model.forward`'s parameters (unless `forward` accepts `**kwargs`).
- Must not hardcode global RNG seeds; the evaluator seeds deterministically via `sha256(stage|shape_id|case_index)`.

### 3.3 `shape_range.json` (Agent-Visible — Schema: [`schemas/shape_range.schema.json`](../schemas/shape_range.schema.json))
Declares the reachable input domain that a generated kernel must handle (no top-level `schema_version` field; `additionalProperties: false`):
- `init_kwargs`: `null` or mapping of parameter name → `value_spec`
- `input_kwargs`: mapping of parameter name → `value_spec`
- `cross_field_invariants` (required): list of Python boolean expression strings (may be `[]`) evaluated over merged `init_kwargs` + `input_kwargs`
- Each `value_spec` is one of:
  - Fixed JSON literal (`null`, `boolean`, `number`, `string`, or fixed `array`)
  - Union spec: `{"one_of": [<value_spec>, ...]}`
  - Typed domain spec (`"type"` required; `additionalProperties: false`):
    - `"type"`: `"null" | "integer" | "number" | "boolean" | "string" | "array" | "object"`
    - Numeric bounds (for `"integer"` / `"number"`): optional `"min"`, `"max"`
    - Discrete set: optional `"values"` (non-empty array)
    - Array/string constraints: optional `"length"` (exact `int` or `{"min": ..., "max": ...}`), `"min_length"`, `"max_length"`, `"items"` (`value_spec`), `"positions"` (list of per-index `value_spec`)
    - Object constraints: optional `"properties"` (`{key: value_spec}`), `"required"` (list of required key strings)
  - Nested mapping spec: plain object without `"type"` or `"one_of"` keys whose values are `value_spec`
- `cross_field_invariants` are evaluated by a bounded recursive AST evaluator (max length 512 chars, max 128 AST nodes, max depth 16; collection size limit 10,000 enforced on allocating built-ins `set` and `sorted`) supporting boolean ops (`and`, `or`, `not`), comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`, `in`, `not in`), numeric-only arithmetic (`+`, `-`, `*`, `//`, `%`, unary `-`), constant/negative indexing (`dims[-1]`), and built-ins `len`, `max`, `min`, `sum`, `set`, `sorted`. Arbitrary calls, attribute access, `**` exponentiation, sequence multiplication, string formatting, and imports are rejected.

### 3.4 `shape_cases.json` (Hidden from Generation Agents — Schema: [`schemas/shape_cases.schema.json`](../schemas/shape_cases.schema.json))
- Top-level JSON object keyed by `shape_id` strings (`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`, e.g., `"0"`, `"1"`).
- Each entry has `additionalProperties: false` and requires `init_kwargs` (`dict | null`) and `input_kwargs` (`dict`).
- Every case must satisfy `shape_range.json` (domain bounds and `cross_field_invariants`) and be unique across the file.
- **Anti-leak**: Never staged into generation workspaces and always deleted by `scripts/cleanup_for_generation.py`.

### 3.5 `collection.json` (Hidden — Schema: [`schemas/collection.schema.json`](../schemas/collection.schema.json))
Records the production deployment context (`additionalProperties: false`):
- `schema_version`: `"atrex.collection.v2"`
- `stage`: `"prefill" | "decode" | "hybrid"`
- `coverage`: `{scope, excluded_families}` (`scope`: non-empty string; `excluded_families`: list of strings)
- `traffic`: `{kind, request_concurrency, request_input_tokens?, request_output_tokens?, cache_state?}`
- `deployment`:
  - `hardware_profile_id`: must match a profile under `configs/hardware/*.yaml`
  - `accelerator_count`: positive integer
  - `serving_mode`: non-empty string (e.g., `"disaggregated_prefill"`, `"disaggregated_decode"`, `"online_serving"`)
  - `parallelism`: `{tp, dp, ep}` (each positive integer)
  - `model`: `{id, revision, runtime_dtype, weight_quantization}`
  - `runtime`: `{framework, version, commit?}`
  - `engine`: engine configuration object (e.g., `max_num_batched_tokens`, `max_num_seqs`)
- `source`: `{kind, manifest_sha256?, shape_observation?, deployment_snapshot?}`
- `quality` (optional): collection-level quality/audit metadata object

### 3.6 `metadata.json` (Hidden — Schema: [`schemas/metadata.schema.json`](../schemas/metadata.schema.json))
Evaluation-only metadata for an operator appearance (`additionalProperties: false`):
- `schema_version`: `"atrex.collection_operator_metadata.v2"` (or `"atrex.collection_operator_metadata.v3"`)
- Required top-level fields: `display_name`, `description`, `operator_family`, `tags` (`list[str]`), `benchmark_contract`, `validation`, `cases`
- Optional top-level fields: `dtype`, `input_dtypes`, `output_dtypes`, `origin`, `scoring`, `workload_provenance`, `real_input_receipt`, `real_inputs`, `data_quality`, `code`, `roofline_cost_model`, `roofline_cost_model_evidence`
- `origin` (optional, `additionalProperties: false`): **sanitized** upstream engine entrypoint (`{framework?, module?, symbol?, version?, notes?}`). Private git URLs, internal clusters, private IPs, and filesystem paths are rejected by the validator.
- `benchmark_contract` (required, `additionalProperties: false`): requires `mutates_inputs` (`list[str]`) and `defined_outputs` (`object`); optional `scratch_inputs`, `output_mask_method`, `input_device_policy` (`"move" | "preserve"`), `correctness_tolerances`, `correctness_min_cases`.
- `validation` (required, `additionalProperties: false`): `{status, correctness_scope, evidence}`.
- `scoring` (optional): collection scoring parameters including `operator_weight` (operator GPU time share in `[0, 1]`).
- `cases` (required): keyed by the exact same `shape_id`s as `shape_cases.json`, holding `dtype_compute`, optional `current_case_sha256`, `description`, `frequency_weight`, `production_performance` (either `{<hardware_key>: {performance_us, ...}}` or flat `{performance_us, ...}` using the collection's `deployment.hardware_profile_id`), optional `input_artifact` (`{url, sha256, size_bytes, tensor_keys}` with public `https://` URL), and optional `roofline_init_kwargs` / `roofline_input_kwargs`.

### 3.7 `roofline.json` (Hidden — Schema: [`schemas/roofline.schema.json`](../schemas/roofline.schema.json))
- `shapes`: keyed by the exact same `shape_id`s as `shape_cases.json`.
- Each shape records `semantic_W_flops` (`{dtype: flops}` or `null`), `semantic_Q_read_bytes` (`>= 0` or `null`), `semantic_Q_write_bytes` (`>= 0` or `null`), optional `SOL_time_ms` (map of hardware name → non-negative ms or `null`), and optional `bottleneck` (`"compute" | "memory" | "balanced" | "communication" | "no_compute"` or `null`).

### 3.8 Optional `solution.py` & Excluded `dag/`
- **`solution.py`**: Optional in V2 and **omitted by default** in open-source datasets. Public benchmarks describe the production engine entrypoint in `metadata.json` (`origin`) and record baseline latencies in `cases[id].production_performance`. If a dataset contributor includes `solution.py`, it must define `class Model` and stays hidden from generation agents.
- **`dag/`**: Internal two-block accuracy DAG drafts depend on private trace captures and are not part of the open-source V2 core schema.

## 4. Validation & CI Gate

Run the validator on any dataset directory:

```bash
# Validate a populated V2 dataset (non-empty)
python scripts/validate_dataset.py --data-dir tests/fixtures/v2_dataset
# or validate an empty V2 skeleton (architecture-only repo)
python scripts/validate_dataset.py --data-dir data --allow-empty
# or installed CLI entrypoint:
atrex-validate-dataset --data-dir tests/fixtures/v2_dataset
```

Checks performed by `validate_dataset`:
1. Directory structure (rejecting stray files under `operators/`, `collections/`, or `collections/<cid>/operators/`) and ID regexes (`operator_id`, `collection_id`, `shape_id`).
2. Required files (`operators/<op>/reference.py` only, collection-scoped `input.py` + JSON files) and zero unused shared operators.
3. Structural and field-level checks aligned with `schemas/*.schema.json` for `collection.json`, `shape_range.json`, `shape_cases.json`, `metadata.json`, and `roofline.json` (plus `jsonschema.Draft202012Validator` cross-checks enforced in `tests/test_dataset_v2.py`).
4. Exact shape ID alignment across `shape_cases.json`, `metadata.json.cases`, and `roofline.json.shapes`, plus canonical duplicate-case rejection (treating integral numeric twins like `16` and `16.0` as duplicates).
5. Every `shape_cases.json` entry satisfies `shape_range.json` ranges/sets and bounded AST `cross_field_invariants`.
6. Fail-closed AST contract checks on `reference.py` (`class Model`, `forward` signature, in-place / container / `del` / 1-hop local helper mutations), `input.py` (statically resolvable `_make_inputs` return keys), `benchmark_contract.mutates_inputs`, and optional `solution.py`.
7. Hardware profile existence check (`configs/hardware/*.{yaml,yml}`, failing explicitly on missing `hardware_dir` or invalid profile YAML) and private path/IP/URL leak rejection across `collection.json`, `metadata.json`, `shape_cases.json`, and `shape_range.json` (permitting safe public `https://` URLs while rejecting private/RFC1918/IPv6/loopback IPs, local paths, UNC paths, and corporate hostnames even in query strings).

## 5. Archiving Legacy V1 (`v0.1.0`)

The final V1 flat-layout commit (`1fa1f0d`, whose package version is `0.1.0`) is preserved read-only as an immutable Git tag and GitHub Release (`v0.1.0`) on `alibaba/atrex-bench`:

```bash
git tag -a v0.1.0 1fa1f0d -m "Atrex-Bench v0.1.0 (Legacy V1 30-operator flat layout archive)"
git push upstream v0.1.0
```
