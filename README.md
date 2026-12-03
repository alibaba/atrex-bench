<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/atrex-bench-logo-dark.png">
  <img src="assets/atrex-bench-logo-light.png" alt="Atrex-Bench" width="55%">
</picture>

**End-to-End Operator Generation Benchmark for Multiple DSLs**

Production-trace driven · Executable PyTorch references · Source-aware metadata

[![status](https://img.shields.io/badge/status-early%20stage-0F766E)](#)
[![python](https://img.shields.io/badge/python-%E2%89%A53.10-3776AB)](#)

</div>

---

Atrex-Bench measures whether an **agent platform + model** stack can turn a PyTorch reference
into a DSL kernel that **compiles**, **runs correctly**, and **approaches the achievable
hardware peak** (speed-of-light, SOL).

Every benchmark target pairs a **shared PyTorch operator** (`data/operators/<op>/reference.py`)
with a **deployment-scoped collection workload** (`data/collections/<cid>/operators/<op>/`)
carrying its input generator, agent-visible shape domain (`shape_range.json`), hidden concrete
evaluation shapes (`shape_cases.json`), sanitized metadata, and cached roofline bounds. The
evaluator runs a candidate through three stages — compile → correctness → performance — and
reports SOL efficiency against the hardware roofline.

<p align="center">
  <img src="assets/atrex-bench-pipeline.png" alt="Atrex-Bench pipeline from production traces to roofline scoring" width="100%">
</p>

## News

- [2026/07] The [preliminary technical report](https://arxiv.org/abs/2607.14541) is released, introducing Atrex-Bench and [Atrex-Kernel-Agent](https://github.com/alibaba/Atrex-Kernel-Agent), a profile-driven agent for iterative GPU kernel optimization.
- [2026/06] The first version of Atrex-Bench is released: a production-trace-driven benchmark focused on compute-limited, memory-rich GPU fleets such as XPU-A and H20.

## Highlights

- **V2 Operator + Collection architecture**: shared PyTorch references live once under
  `data/operators/`, while each production deployment (`model × stage × hardware × parallelism`)
  lives under `data/collections/` with its own weights, `shape_range.json`, hidden
  `shape_cases.json`, and roofline bounds.
- **4 DSL backends** out of the box: Triton, Gluon, FlyDSL, CuteDSL.
- **Multi-vendor GPUs**: the same operators, references, and evaluator run on both AMD (ROCm) and NVIDIA (CUDA), with prebuilt images for each.
- **Three-stage evaluator**: compile, numerical correctness, and performance vs. roofline SOL, supporting native V2 (`--collection`/`--operator`) and backward-compatible V1 `--reference-dir` bundles.
- **Generation harness** that drives an LLM CLI (Claude Code / Codex) inside a scoped workspace.
- **Optional optimization agent**: [Atrex Kernel Agent](https://github.com/alibaba/atrex-kernel-agent)
  provides a profile-driven workflow for GPU kernel implementation and iterative optimization.
- **Leak-resistant by design**: a one-shot cleanup strips the checkout to the agent-visible
  surface (`reference.py`, `input.py`, `shape_range.json`); `shape_cases.json`,
  `collection.json`, `metadata.json`, and `roofline.json` are never staged for the agent.

## Environment

Everything runs inside a container — a **clean runtime** with PyTorch, GPU-accelerated kernels, Node 22, and the Claude Code / Codex CLIs, and **no project code**.
You `git clone` the repo *inside* the container (see [Usage](#usage)), so the code you run is
always your own checkout — no host mounts.

We provide prebuilt images for both AMD and NVIDIA GPUs:

| Platform | Image |
|----------|-------|
| AMD (ROCm) | `treinfra/atrex-bench:rocm7.2_ubuntu22.04_py3.10_pytorch_release_2.10.0` |
| NVIDIA (CUDA) | `treinfra/atrex-bench:2.10.0-cuda12.8-cudnn9-devel` |

**1 · Pull or build the image** for your GPU platform:

```bash
# AMD GPU (ROCm)
docker pull treinfra/atrex-bench:rocm7.2_ubuntu22.04_py3.10_pytorch_release_2.10.0
# or build from source:
docker build -t atrex-bench:rocm -f docker/Dockerfile.rocm .

# NVIDIA GPU (CUDA)
docker pull treinfra/atrex-bench:2.10.0-cuda12.8-cudnn9-devel
# or build from source:
docker build -t atrex-bench:cuda -f docker/Dockerfile.cuda .
```

**2 · Start the container.** Everything under [Usage](#usage) — including your API key — runs inside this shell:

```bash
# AMD GPU
docker run -it --rm \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  treinfra/atrex-bench:rocm7.2_ubuntu22.04_py3.10_pytorch_release_2.10.0

# NVIDIA GPU
docker run -it --rm \
  --gpus all \
  treinfra/atrex-bench:2.10.0-cuda12.8-cudnn9-devel
```

## Usage

Everything below runs **inside the container** you started above (Python ≥ 3.10 and PyTorch
already ship in the image). The example uses the ROCm image; on the CUDA image the commands are
the same, except you skip `source /opt/venv/bin/activate` (it ships PyTorch in the system Python).

### 1 · Configure the agent CLI

Point Claude Code at your API key. Append this to `~/.bashrc` — fill in your own
`ANTHROPIC_API_KEY` (and set `ANTHROPIC_BASE_URL` only if you go through a gateway instead of
the official API):

```bash
case ":$PATH:" in
  *":$HOME/.local/bin:"*) ;;
  *) export PATH="$HOME/.local/bin:$PATH" ;;
esac
export CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=1
export IS_SANDBOX=1
export ANTHROPIC_API_KEY="<YOUR_ANTHROPIC_API_KEY>"
# export ANTHROPIC_BASE_URL="<YOUR_API_BASE_URL>"   # optional: custom gateway
export ANTHROPIC_MODEL="<YOUR_MODEL>"
claude() {
  command claude --dangerously-skip-permissions --effort max "$@"
}
```

Reload it with `source ~/.bashrc`. (Prefer Codex? Export `OPENAI_API_KEY` instead and pass
`--cli codex` below.)

### 2 · Clone and run

Generation and evaluation run as **separate sessions** (e.g. separate pods). The generation
agent has full filesystem access, so its pod must never hold the answer files (`metadata.json`,
`roofline.json`, the evaluator) — otherwise it can just read the targets. So you clone the repo
and **strip those files in place** before generating; evaluation uses its own fresh, full clone.

#### Generate

`git clone` the repo, run the cleanup script, then generate:

```bash
set -euo pipefail
git clone https://github.com/alibaba/atrex-bench.git && cd atrex-bench
source /opt/venv/bin/activate                    # activate the bundled venv (ROCm image)
python scripts/cleanup_for_generation.py && \
pip install -e . --no-deps --no-build-isolation && \
python scripts/run_generate.py \
  --collection <collection_id> \
  --operator <operator_id> \
  --backend flydsl \
  --cli claude \
  --output-dir outputs/<collection_id>/<operator_id>_flydsl \
  --mirror-trace
```

`cleanup_for_generation.py` keeps only each V2 operator's `reference.py` / `input.py` /
`shape_range.json` (or legacy V1 `shapes.json`), the `prompt/` templates, and the minimal
generation runner; it deletes `shape_cases.json`, `collection.json`, `metadata.json`,
`roofline.json`, `solution.py`, `schemas/`, `configs/`, the evaluator, `tests/`, docs, and the
`.git` history so evaluation shapes, provenance, and SOL targets cannot leak. It rewrites the
checkout **in place** — copy out your generated kernel before evaluating, and never run cleanup
in an evaluation session.

- Backends: `triton`, `gluon`, `flydsl`, `cutedsl`. CLI: `--cli claude` (default) or `--cli codex`.
- Each run writes `generated_kernel.py` plus a `generation.json` bundle and a trace sidecar
  under the output directory.

##### Generate with Atrex Kernel Agent

[Atrex Kernel Agent](https://github.com/alibaba/atrex-kernel-agent) provides the
`gpu-kernel-optimizer` skill for profile-driven kernel implementation and optimization.
Follow its
[Interactive Skill installation guide](https://github.com/alibaba/atrex-kernel-agent#route-1-interactive-skill-skillmd)
before running the command below.

The default AKA installation base is `~/aka_kernel_opt`. If you installed AKA with a custom
prefix, set `AKA_HOME` to that prefix. `run_generate.py` does not take a skill-directory
argument; it lets the selected CLI discover skills from its config home. Point that config
home at the matching AKA subdirectory when launching generation.

The optimizer requires an explicit target platform. Set the platform in the selected
backend's optimizer prompt before generating:

```bash
AKA_HOME="$HOME/aka_kernel_opt"
TARGET_GPU="<TARGET_GPU_MODEL>"
sed -i "s/for the target GPU/for the ${TARGET_GPU} GPU/" \
  prompt/flydsl/generate_kernel_with_optimizer.md

CLAUDE_CONFIG_DIR="$AKA_HOME/.claude" \
python scripts/run_generate.py \
  --collection <collection_id> \
  --operator <operator_id> \
  --backend flydsl \
  --template prompt/flydsl/generate_kernel_with_optimizer.md \
  --cli claude \
  --output-dir outputs/<collection_id>/<operator_id>_flydsl_agent \
  --mirror-trace \
  --skill
```

For Codex, set `CODEX_HOME="$AKA_HOME/.codex"` and use `--cli codex`. Ensure
that `$CODEX_HOME/config.toml` contains a top-level `model = "..."` entry.

The optimizer template explicitly invokes `gpu-kernel-optimizer`; `--skill` enables the
tools required by its workflow. Runs generated with `--skill` use a different agent workflow
and must not be compared directly with non-skill runs.

#### Evaluate

Evaluation needs the **full** repo (`metadata.json`, `roofline.json`, `configs/`, and the
evaluator), so run it in a **separate session** with a fresh clone you do _not_ strip:

```bash
git clone https://github.com/alibaba/atrex-bench.git && cd atrex-bench
source /opt/venv/bin/activate                    # activate the bundled venv (ROCm image)
pip install -e . --no-deps --no-build-isolation  # deps already ship in the image

python scripts/run_eval.py \
  --input path/to/generated_kernel.py \
  --collection <collection_id> \
  --operator <operator_id> \
  --data-dir data \
  --output results/run \
  --num-correctness-cases 5 \
  --bench-iters 3
```

- `--input` — the candidate from the generate stage (a single file exposing `class Model`).
  Bring the `generated_kernel.py` you produced into this session and point `--input` at it.
- `--collection` + `--operator` (with optional `--data-dir`, default `data`) — selects a V2
  collection appearance (`data/collections/<cid>/operators/<op>`). You may also pass
  `--reference-dir data/collections/<cid>/operators/<op>` directly, or point `--reference-dir`
  at a legacy V1 flat operator directory for backward compatibility.
- `--num-correctness-cases` / `--bench-iters` — correctness samples per shape (default 1) and
  timed perf iterations (default 100).
- The output directory archives every input artifact plus `eval_result.json`.

Measure the `torch.compile` baseline instead of a candidate:

```bash
python scripts/run_eval.py \
  --torch-compile \
  --collection <collection_id> \
  --operator <operator_id> \
  --output results/torch_compile
```

Compare a candidate (B) with a baseline (A) using a counterbalanced A-B-B-A
schedule in one evaluator invocation:

```bash
python scripts/run_eval.py \
  --baseline-input path/to/baseline_kernel.py \
  --input path/to/candidate_kernel.py \
  --collection <collection_id> \
  --operator <operator_id> \
  --output results/run_abba
```

Each of the four runs performs the full compile, correctness, and performance
pipeline in an isolated worker. The top-level `eval_result.json` reports the
per-shape and aggregate candidate speedup over the baseline. With managed clock
locking, one lock and monitoring session covers the complete A-B-B-A sequence.
Add `--lock-clocks` to select the assigned GPU's maximum SM frequency automatically,
or pass `--gpu-clock-mhz` to choose an explicit target. With Ray Data, each GPU
worker resolves its own maximum. Observed frequency verification and restoration
remain separate evidence; see [clock locking](docs/run_eval_clock_lock.md).

To evaluate an explicit shape subset, add `--shape-ids 0,2` or
`--shape-ids @ids.json` (a JSON array of original shape IDs). The SDK config field
is `shape_ids`. Selection keeps the full reference bundle and the same RNG
seeds, tolerances, and timing settings as a serial run. Candidate, Torch compile,
and ABBA modes support it. Results mark the selected IDs and partial coverage in
`shape_selection`.

Run disjoint shards on independent GPUs, then merge their result dictionaries
or JSON paths with `atrex_bench.merge_evaluation_shards(shards, output="merged.json")`.
Merging requires complete coverage by default. Pass `shape_ids=[...]` to merge
an explicit subset, and `failed_shapes=[{"shape_id": "2", "reason": "worker_retry_exhausted", "retries": 3}]`
only when terminal failure evidence accounts for every missing selected shape.
Input/evaluator hashes, settings, hardware, toolchain, and seeds must still match. See the
[shape shard contract and Gateway examples](docs/run_eval_cli_contract.md#explicit-shape-shards-and-offline-merging)
for `agate eval --shape-shards` and manual subset usage.

Inside an existing Ray cluster, Atrex-Bench can split the full shape set or an
explicit `--shape-ids` subset and merge the report automatically:

```bash
python scripts/run_eval.py --distribution ray_data --ray-max-workers 4 \
  --ray-shapes-per-shard 1 --input candidate.py \
  --collection <collection_id> --operator <operator_id> \
  --output results/distributed
```

The same options work in `evaluate(config)`. The CPU driver snapshots the full
reference and evaluator sources. The Ray Data pool defaults to one GPU worker per
shard; an explicit positive worker limit caps that count. Each actor reserves one
GPU and runs the ordinary
evaluator in fresh subprocesses. The report retains driver placement and per-shard
actor/node IDs, interpreter, GPU assignment, and execution times so callers can
verify worker overlap instead of inferring it from the configured maximum. These
times cover shard evaluations, not individual CUDA kernels. Node-local driver
versions are retained per shard; the merged report uses `driver_version: null`
because its work spans independently managed nodes.
GPU model/architecture and software runtime must still match. Install
`atrex-bench[ray]` with matching native dependencies in the driver and worker
images. See the [Ray Data runtime and cleanup contract](docs/run_eval_cli_contract.md#automatic-ray-data-distribution)
for file transport, clock locking, ABBA, and lifecycle requirements.
Worker/node failures retry only the affected shard (up to three retries by default, four total attempts). Successful
shard reports are committed on the driver node and reused even if their worker reply
is lost. Candidate failures are not retried. The admitted GPU worker limit remains
unchanged; a driver/registry loss fails the run instead of replaying successful work.
After exhausted worker retries, completed shards are returned and failed shapes are
listed in `shape_selection.failed_shapes`; all-shard failure still fails the run.
`partial=true` can mean either subset selection or failed shapes. Lost-worker attempt
endpoints are observed upper bounds (`end_time_estimated=true`), not exact GPU usage.

![Ray Data execution architecture](docs/diagrams/ray-data-execution.png)

See the [architecture and failure-path diagrams](docs/ray_data_architecture.md)
for the bounded worker pool, result commits, retries and cleanup mapped to code.

## Repository Layout

```text
atrex-bench/
├── configs/            # hardware SKU profiles (roofline peaks)
├── data/               # V2 dataset root: operators/ + collections/ (+ data/README.md)
├── docs/               # V2 schema, CLI contract, roofline, clock-lock, Ray Data docs
├── prompt/             # generation-stage prompt templates
├── schemas/            # Draft 2020-12 JSON Schemas for V2 dataset files
├── scripts/            # CLI entrypoints: validate, generate, cleanup, eval, roofline
├── site/               # Astro static benchmark portal (Collection + Operator views)
├── src/atrex_bench/    # package: dataset resolver/validator, generator, evaluator, SDK
└── tests/              # unit + end-to-end tests (including synthetic V2 fixtures)
```

## Data Format (V2)

Atrex-Bench V2 decouples shared operator semantics (`data/operators/`) from deployment-scoped
workloads (`data/collections/`):

```text
data/
├── operators/<operator_id>/
│   └── reference.py        # shared class Model(nn.Module)                (agent-visible)
└── collections/<collection_id>/
    ├── collection.json     # model, stage, hardware, parallelism, traffic (hidden)
    └── operators/<operator_id>/
        ├── input.py          # _make_inputs(**kwargs) -> dict[str, Tensor] (agent-visible)
        ├── shape_range.json  # domain + cross_field_invariants             (agent-visible)
        ├── shape_cases.json  # concrete evaluation shapes                  (hidden)
        ├── metadata.json     # weight, sanitized origin, T_Prod, contracts (hidden)
        └── roofline.json     # cached W / Q / SOL_time_ms per device       (hidden)
```

See [`data/README.md`](data/README.md) and [`docs/dataset_schema_v2.md`](docs/dataset_schema_v2.md)
for the complete V2 schema specification, validation commands, and maintenance workflow.

Validate a V2 dataset and its roofline cache:

```bash
# For a populated V2 dataset (pass --allow-empty on the empty skeleton before collections are published)
python scripts/validate_dataset.py --data-dir data --allow-empty
python scripts/validate_dataset.py --data-dir tests/fixtures/v2_dataset
python scripts/static_roofline_check.py --data-root data --allow-empty
python scripts/static_roofline_check.py --data-root tests/fixtures/v2_dataset
```

## Datasets & Legacy V1 Archive

Curated V2 production benchmark collections are published under `data/collections/` and
`data/operators/` in incremental dataset releases. Until the first V2 collection lands on `main`,
`data/` ships as an empty validated V2 skeleton; for local V2 end-to-end testing and CI, use the
bundled synthetic V2 dataset at `tests/fixtures/v2_dataset/`.

The initial **30** flat-layout V1 operators (`atrex_001`–`atrex_030`) are preserved unmodified
under the immutable [`v0.1.0`](https://github.com/alibaba/atrex-bench/releases/tag/v0.1.0)
release tag. Downstream callers that expect legacy flat `data/<op>/{reference.py,input.py,shapes.json}`
directories can retrieve the pinned V1 corpus directly:

```bash
# Option 1: shallow clone pinned to v0.1.0
git clone --branch v0.1.0 --depth 1 https://github.com/alibaba/atrex-bench.git atrex-bench-v0.1.0

# Option 2: export only the V1 data/ tree from an existing clone
git fetch origin tag v0.1.0
mkdir -p /tmp/atrex-v1 && git archive v0.1.0 data | tar -x -C /tmp/atrex-v1
```

The evaluator remains backward-compatible with V1 `--reference-dir` bundles.

When adding or updating collection data, keep `shape_range.json`, `shape_cases.json`,
`metadata.json`, and `roofline.json` aligned, refresh `SOL_time_ms` through
`scripts/roofline.py`, and verify with `scripts/validate_dataset.py` and
`scripts/static_roofline_check.py`.

See [SOL semantics](docs/roofline_semantics.md) for the optional dispatch-latency
floor.

## Citation

Please cite our [paper](https://arxiv.org/abs/2607.14541) if it is helpful to your research.

```bibtex
@misc{atrex2026,
  title         = {Are LLM-Generated GPU Kernels Production-Ready? A Trace-Driven Benchmark and Optimization Agent},
  author        = {Lingyun Yang and Yuxiao Wang and Shenghao Liang and Linfeng Yang and Daocheng Ying and Chunbo You and Rui Zhang and Luping Wang and Yinghao Yu and Guodong Yang and Liping Zhang},
  year          = {2026},
  eprint        = {2607.14541},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2607.14541}
}
```

## License

Licensed under the [Apache License 2.0](LICENSE).

Copyright 2026 Alibaba Group.
