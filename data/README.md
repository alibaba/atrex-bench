# Atrex-Bench Data Layout (V2: Operator + Collection)

`data/` organizes benchmarks into two decoupled layers so shared operator semantics can be reused cleanly across different deployment workloads without conflating unrelated shapes:

1. **`data/operators/<operator_id>/`** — reusable PyTorch computation definitions (`reference.py`).
2. **`data/collections/<collection_id>/`** — deployment-scoped workloads (model × stage × hardware × parallelism) holding per-operator input builders (`input.py`), agent-visible shape domains (`shape_range.json`), hidden evaluation shapes (`shape_cases.json`), metadata, and roofline bounds.

See [`docs/dataset_schema_v2.md`](../docs/dataset_schema_v2.md) for the complete specification and [`schemas/`](../schemas/) for the Draft 2020-12 JSON Schemas.

## Directory Layout

```text
data/
├── README.md
├── operators/
│   └── <operator_id>/
│       └── reference.py        # Shared PyTorch semantics: class Model(nn.Module)
└── collections/
    └── <collection_id>/
        ├── collection.json     # Model, stage, hardware_profile_id, parallelism, traffic
        └── operators/
            └── <operator_id>/
                ├── input.py          # _make_inputs(**kwargs) -> dict[str, Tensor]
                ├── shape_range.json  # Agent-visible parameter ranges & cross_field_invariants
                ├── shape_cases.json  # Concrete evaluation shapes (HIDDEN from generation agents)
                ├── metadata.json     # Weight, sanitized engine origin, T_Prod, benchmark_contract
                ├── roofline.json     # Semantic W/Q and per-hardware SOL_time_ms
                └── solution.py       # Optional; omitted by default in open-source datasets
```

## Visibility Layers

| File | Responsibility | Agent-Visible | Release-Visible |
|---|---|:---:|:---:|
| `data/operators/<op>/reference.py` | Shared `class Model(nn.Module)` computation semantics | ✅ | ✅ |
| `.../input.py` | Exposes `_make_inputs(**input_kwargs) -> dict[str, Tensor]` | ✅ | ✅ |
| `.../shape_range.json` | Allowed `init_kwargs` / `input_kwargs` domain + `cross_field_invariants` | ✅ | ✅ |
| `.../shape_cases.json` | Concrete evaluation shape suite (`init_kwargs` + `input_kwargs`) | ❌ | ✅ |
| `.../metadata.json` | Collection weight, sanitized engine entrypoint, `T_Prod`, tolerance contracts | ❌ | ✅ |
| `.../roofline.json` | Semantic W/Q and per-hardware `SOL_time_ms` | ❌ | ✅ |
| `data/collections/<cid>/collection.json` | Deployment manifest (model, stage, hardware, parallelism, traffic) | ❌ | ✅ |
| `.../solution.py` (optional) | Optional reference kernel implementation (omitted by default) | ❌ | Optional |

For **V2 datasets**, `scripts/cleanup_for_generation.py` and `atrex_bench.generate.stage_generation_access` enforce this boundary fail-closed by allowlist (and `--stage-path` rejects any hidden benchmark file or `.git` directory): generation-stage agents receive only `reference.py`, `input.py`, and `shape_range.json`, and never see `shape_cases.json`, `collection.json`, `metadata.json`, `roofline.json`, or `solution.py`.

> **Legacy V1 compatibility note**: Legacy V1 flat directories (`data/<op>/`) have no separate `shape_range.json`; in V1 compatibility mode, `shapes.json` is staged alongside `reference.py` and `input.py`, while `metadata.json` and `roofline.json` remain withheld.

## Validating a Dataset

```bash
# Validate a populated V2 dataset (non-empty)
python scripts/validate_dataset.py --data-dir tests/fixtures/v2_dataset

# Validate an empty V2 skeleton (architecture-only branch)
python scripts/validate_dataset.py --data-dir data --allow-empty

# Validate saved roofline SOL numbers against hardware YAML specs
python scripts/static_roofline_check.py --data-root tests/fixtures/v2_dataset
# Or on an empty V2 skeleton:
python scripts/static_roofline_check.py --data-root data --allow-empty
```

A self-contained synthetic V2 reference dataset lives in `tests/fixtures/v2_dataset/` for local testing and CI verification.

## Legacy V1 Archive (`v0.1.0`)

The initial 30 flat-layout operators (`data/<op>/{reference.py,input.py,shapes.json,metadata.json,roofline.json}` + `data/operator_importance.json`) are archived read-only at release tag **`v0.1.0`** on [`alibaba/atrex-bench`](https://github.com/alibaba/atrex-bench/releases/tag/v0.1.0). Retrieve them via `git clone --branch v0.1.0 --depth 1 https://github.com/alibaba/atrex-bench.git` or `git archive v0.1.0 data | tar -x -C /path/to/v1_data`.

The evaluator (`scripts/run_eval.py`, `atrex_bench.evaluate`, `atrex_bench.shards`, `atrex_bench.ray_data`) remains backward-compatible with legacy V1 `--reference-dir` bundles.
