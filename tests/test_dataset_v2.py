"""Comprehensive tests for Atrex-Bench V2 (Operator + Collection) architecture."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from atrex_bench import (
    AtrexConfigError,
    evaluate,
    merge_evaluation_shards,
    resolve_reference_bundle,
    validate_dataset,
)
from atrex_bench.dataset.resolver import (
    detect_dataset_layout,
    is_v2_appearance_dir,
    iter_v2_appearances,
    resolve_metadata_dtype,
)
from atrex_bench.dataset.validation import (
    ValidationError,
    canonical_json,
    canonical_sha256,
    collection_content_id,
)
from atrex_bench.eval.correctness import check_correctness
from atrex_bench.eval.estimate import estimate
from atrex_bench.eval.flops import estimate_theoretical_flops
from atrex_bench.eval.performance import benchmark_performance
from atrex_bench.generate import (
    GenerationRun,
    generate_kernel,
    get_generation_bundle_path,
    stage_generation_access,
)
from atrex_bench.ray_data import _snapshot_sources

REPO_ROOT = Path(__file__).resolve().parents[1]
V2_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "v2_dataset"
V1_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "references" / "atrex_001"
SCHEMAS_DIR = REPO_ROOT / "schemas"
HARDWARE_DIR = REPO_ROOT / "configs" / "hardware"


def _copy_v2_fixture(dst: Path) -> Path:
    shutil.copytree(V2_FIXTURE, dst)
    return dst


# ---------------------------------------------------------------------------
# 1. Resolver tests
# ---------------------------------------------------------------------------


def test_resolver_v2_by_collection_and_operator() -> None:
    bundle = resolve_reference_bundle(
        collection="demo_llm_h20_bf16_tp2_prefill",
        operator="rms_norm_bf16",
        data_dir=V2_FIXTURE,
        require_files=True,
    )
    assert bundle.is_v2 is True
    assert bundle.layout == "v2"
    assert bundle.collection_id == "demo_llm_h20_bf16_tp2_prefill"
    assert bundle.operator_id == "rms_norm_bf16"
    assert bundle.artifact_name == "demo_llm_h20_bf16_tp2_prefill__rms_norm_bf16"
    assert bundle.display_id == "demo_llm_h20_bf16_tp2_prefill/rms_norm_bf16"
    assert bundle.reference_path == (V2_FIXTURE / "operators/rms_norm_bf16/reference.py").resolve()
    assert bundle.shapes_path.name == "shape_cases.json"
    assert (
        bundle.shape_range_path is not None and bundle.shape_range_path.name == "shape_range.json"
    )
    assert bundle.collection_path is not None and bundle.collection_path.is_file()


def test_resolver_v2_by_direct_appearance_dir() -> None:
    appearance_dir = (
        V2_FIXTURE / "collections" / "demo_llm_h20_bf16_tp2_decode" / "operators" / "rms_norm_bf16"
    )
    assert is_v2_appearance_dir(appearance_dir) is True
    bundle = resolve_reference_bundle(reference_dir=appearance_dir, require_files=True)
    assert bundle.is_v2 is True
    assert bundle.collection_id == "demo_llm_h20_bf16_tp2_decode"
    assert bundle.operator_id == "rms_norm_bf16"
    assert bundle.reference_path == (V2_FIXTURE / "operators/rms_norm_bf16/reference.py").resolve()


def test_resolver_v2_shared_input_fallback(tmp_path: Path) -> None:
    root = _copy_v2_fixture(tmp_path / "data")
    appearance = root / "collections/demo_llm_h20_bf16_tp2_decode/operators/rms_norm_bf16"
    shared_op = root / "operators/rms_norm_bf16"
    # Move collection-local input.py to shared operators/<op>/input.py
    shutil.move(str(appearance / "input.py"), str(shared_op / "input.py"))

    bundle = resolve_reference_bundle(reference_dir=appearance, require_files=True)
    assert bundle.input_path == (shared_op / "input.py").resolve()


def test_resolver_v1_backward_compat() -> None:
    assert is_v2_appearance_dir(V1_FIXTURE) is False
    bundle = resolve_reference_bundle(reference_dir=V1_FIXTURE, require_files=True)
    assert bundle.is_v2 is False
    assert bundle.layout == "v1"
    assert bundle.collection_id is None
    assert bundle.operator_id == "atrex_001"
    assert bundle.shapes_path.name == "shapes.json"


def test_resolver_rejects_path_traversal_and_conflicting_selectors() -> None:
    with pytest.raises(ValueError, match="single path segment"):
        resolve_reference_bundle(
            collection="../evil",
            operator="rms_norm_bf16",
            data_dir=V2_FIXTURE,
        )
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_reference_bundle(
            reference_dir=V1_FIXTURE,
            collection="demo_llm_h20_bf16_tp2_prefill",
            operator="rms_norm_bf16",
        )


def test_detect_layout_and_iter_appearances() -> None:
    assert detect_dataset_layout(V2_FIXTURE) == "v2"
    assert detect_dataset_layout(REPO_ROOT / "data") == "v2"
    assert detect_dataset_layout(V1_FIXTURE.parent) == "v1"
    appearances = iter_v2_appearances(V2_FIXTURE)
    assert [b.display_id for b in appearances] == [
        "demo_llm_h20_bf16_tp2_decode/rms_norm_bf16",
        "demo_llm_h20_bf16_tp2_prefill/rms_norm_bf16",
        "demo_llm_h20_bf16_tp2_prefill/silu_and_mul_bf16",
    ]


def test_resolve_metadata_dtype_v1_and_v2() -> None:
    assert resolve_metadata_dtype({"dtype": "fp8_e4m3"}) == "fp8_e4m3"
    v2_md = {
        "cases": {
            "0": {"dtype_compute": "bf16"},
            "1": {"dtype_compute": "bf16"},
        }
    }
    assert resolve_metadata_dtype(v2_md) == "bf16"
    assert resolve_metadata_dtype(v2_md, shape_id="1") == "bf16"


# ---------------------------------------------------------------------------
# 2. Validator & JSON Schema tests
# ---------------------------------------------------------------------------


def test_validate_dataset_passes_on_v2_fixture_and_empty_skeleton() -> None:
    summary = validate_dataset(V2_FIXTURE, hardware_dir=HARDWARE_DIR)
    assert summary.operator_count == 2
    assert summary.collection_count == 2
    assert summary.appearance_count == 3
    assert summary.shape_case_count == 5

    empty_summary = validate_dataset(
        REPO_ROOT / "data", hardware_dir=HARDWARE_DIR, allow_empty=True
    )
    assert empty_summary.collection_count == 0
    assert empty_summary.operator_count == 0

    with pytest.raises(ValidationError, match="empty_dataset"):
        validate_dataset(REPO_ROOT / "data", hardware_dir=HARDWARE_DIR, allow_empty=False)


def test_canonical_hashing_and_collection_content_id_stability() -> None:
    assert canonical_json({"b": 1, "a": 2}) == b'{"a":2,"b":1}'
    assert canonical_sha256({"b": 1, "a": 2}) == canonical_sha256({"a": 2, "b": 1})
    manifest_path = V2_FIXTURE / "collections" / "demo_llm_h20_bf16_tp2_prefill" / "collection.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cid1 = collection_content_id(manifest)
    cid2 = collection_content_id(dict(reversed(list(manifest.items()))))
    assert cid1 == cid2 and cid1.startswith("collection-") and len(cid1) == len("collection-") + 12


def test_json_schemas_validate_v2_fixture() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    validators = {
        schema_path.name.replace(".schema.json", ""): jsonschema.Draft202012Validator(
            json.loads(schema_path.read_text(encoding="utf-8"))
        )
        for schema_path in SCHEMAS_DIR.glob("*.schema.json")
    }
    assert set(validators) == {
        "collection",
        "shape_range",
        "shape_cases",
        "metadata",
        "roofline",
    }
    for col_dir in (V2_FIXTURE / "collections").iterdir():
        validators["collection"].validate(
            json.loads((col_dir / "collection.json").read_text(encoding="utf-8"))
        )
        for op_dir in (col_dir / "operators").iterdir():
            for name in ("shape_range", "shape_cases", "metadata", "roofline"):
                validators[name].validate(
                    json.loads((op_dir / f"{name}.json").read_text(encoding="utf-8"))
                )


def test_validator_rejects_shape_out_of_range(tmp_path: Path) -> None:
    root = _copy_v2_fixture(tmp_path / "data")
    cases_path = (
        root / "collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16/shape_cases.json"
    )
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    cases["0"]["input_kwargs"]["num_tokens"] = 999999  # exceeds max=4096
    cases_path.write_text(json.dumps(cases), encoding="utf-8")

    with pytest.raises(ValidationError, match="shape_outside_range"):
        validate_dataset(root, hardware_dir=HARDWARE_DIR)


def test_validator_rejects_failed_invariant_and_unsafe_ast(tmp_path: Path) -> None:
    root = _copy_v2_fixture(tmp_path / "data")
    range_path = (
        root / "collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16/shape_range.json"
    )
    sr = json.loads(range_path.read_text(encoding="utf-8"))
    sr["cross_field_invariants"] = ["num_tokens > 10000"]
    range_path.write_text(json.dumps(sr), encoding="utf-8")
    with pytest.raises(ValidationError, match="invalid_shape_invariant"):
        validate_dataset(root, hardware_dir=HARDWARE_DIR)

    # Unsafe AST expression must be rejected
    sr["cross_field_invariants"] = ["__import__('os').system('echo leak') == 0"]
    range_path.write_text(json.dumps(sr), encoding="utf-8")
    with pytest.raises(ValidationError, match="invalid_shape_invariant|unsupported|forbidden"):
        validate_dataset(root, hardware_dir=HARDWARE_DIR)


def test_validator_rejects_private_leak_but_allows_public_https_url(tmp_path: Path) -> None:
    root = _copy_v2_fixture(tmp_path / "data")
    md_path = (
        root / "collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16/metadata.json"
    )
    md = json.loads(md_path.read_text(encoding="utf-8"))
    # Public https URL in input_artifact.url is permitted
    md["cases"]["0"]["input_artifact"] = {
        "url": "https://huggingface.co/datasets/example/case0.pt",
        "sha256": "a" * 64,
        "size_bytes": 1024,
        "tensor_keys": ["x", "weight"],
    }
    md_path.write_text(json.dumps(md), encoding="utf-8")
    validate_dataset(root, hardware_dir=HARDWARE_DIR)

    # Internal OSS/corporate path must be rejected
    md["origin"]["entrypoint"] = "oss://internal-bucket/private/kernel.py"
    md_path.write_text(json.dumps(md), encoding="utf-8")
    with pytest.raises(ValidationError, match="release_path_leak"):
        validate_dataset(root, hardware_dir=HARDWARE_DIR)


def test_validator_rejects_unused_operator_and_unknown_hardware(tmp_path: Path) -> None:
    root = _copy_v2_fixture(tmp_path / "data")
    orphan = root / "operators" / "orphan_op_bf16"
    orphan.mkdir()
    (orphan / "reference.py").write_text(
        "import torch\nclass Model(torch.nn.Module):\n"
        "    def forward(self, x):\n        return x\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="unused|orphan_op_bf16"):
        validate_dataset(root, hardware_dir=HARDWARE_DIR)
    shutil.rmtree(orphan)

    col_path = root / "collections/demo_llm_h20_bf16_tp2_prefill/collection.json"
    col = json.loads(col_path.read_text(encoding="utf-8"))
    col["hardware_profile_id"] = "NONEXISTENT_GPU_9000"
    col_path.write_text(json.dumps(col), encoding="utf-8")
    with pytest.raises(ValidationError, match="hardware_profile_id"):
        validate_dataset(root, hardware_dir=HARDWARE_DIR)


def test_validator_accepts_optional_solution_py_with_model(tmp_path: Path) -> None:
    root = _copy_v2_fixture(tmp_path / "data")
    sol_path = (
        root / "collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16/solution.py"
    )
    sol_path.write_text(
        "import torch\nclass Model(torch.nn.Module):\n"
        "    def forward(self, x, weight):\n        return x\n",
        encoding="utf-8",
    )
    validate_dataset(root, hardware_dir=HARDWARE_DIR)

    sol_path.write_text("def not_a_model():\n    return 1\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="solution.py"):
        validate_dataset(root, hardware_dir=HARDWARE_DIR)


# ---------------------------------------------------------------------------
# 3. Anti-leak generation staging tests
# ---------------------------------------------------------------------------


def test_v2_stage_generation_access_strictly_withholds_shape_cases_and_secrets() -> None:
    appearance_dir = (
        V2_FIXTURE / "collections" / "demo_llm_h20_bf16_tp2_prefill" / "operators" / "rms_norm_bf16"
    )
    template = REPO_ROOT / "prompt" / "triton" / "generate_kernel.md"

    with stage_generation_access(template, appearance_dir) as access:
        staged_input = access.workspace_root / "input"
        staged_names = sorted(p.name for p in staged_input.iterdir())
        assert staged_names == ["input.py", "reference.py", "shape_range.json"]
        # CRITICAL anti-leak assertions:
        for forbidden in (
            "shape_cases.json",
            "shapes.json",
            "metadata.json",
            "roofline.json",
            "collection.json",
            "solution.py",
        ):
            assert not (staged_input / forbidden).exists(), f"{forbidden} leaked into workspace!"


def test_v2_generate_kernel_records_collection_and_withholds_shape_cases(
    monkeypatch, tmp_path: Path
) -> None:
    appearance_dir = (
        V2_FIXTURE / "collections" / "demo_llm_h20_bf16_tp2_prefill" / "operators" / "rms_norm_bf16"
    )
    template = REPO_ROOT / "prompt" / "triton" / "generate_kernel.md"
    out_path = tmp_path / "generated_kernel.py"
    seen_files: list[str] = []

    def fake_run(prompt, cli, model, access=None, *, trace_path, **_kwargs):
        assert access is not None
        seen_files.extend(sorted(p.name for p in (access.workspace_root / "input").iterdir()))
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text("", encoding="utf-8")
        (access.workspace_root / "generated_kernel.py").write_text("# kernel\n", encoding="utf-8")
        return GenerationRun(
            cli=cli,
            model=model,
            command=[cli],
            returncode=0,
            output="",
            stderr="",
            trace="",
            trace_format="jsonl",
        )

    monkeypatch.setattr("atrex_bench.generate.run_generator_cli", fake_run)
    generate_kernel(template, appearance_dir, out_path, cli="codex", model="test-model")
    assert seen_files == ["input.py", "reference.py", "shape_range.json"]
    bundle = json.loads(get_generation_bundle_path(out_path).read_text(encoding="utf-8"))
    assert bundle["kernel"]["name"] == "rms_norm_bf16"
    assert bundle["kernel"]["collection"] == "demo_llm_h20_bf16_tp2_prefill"


# ---------------------------------------------------------------------------
# 4. Evaluator, SDK, ABBA, Shards & Ray Data snapshot tests on V2
# ---------------------------------------------------------------------------


def test_v2_direct_eval_correctness_performance_estimate_flops() -> None:
    appearance = (
        V2_FIXTURE / "collections" / "demo_llm_h20_bf16_tp2_prefill" / "operators" / "rms_norm_bf16"
    )
    candidate = V2_FIXTURE / "operators" / "rms_norm_bf16" / "reference.py"

    corr = check_correctness(appearance, candidate, shape_id="0", device="cpu")
    assert corr.status == "passed"

    perf = benchmark_performance(
        candidate, appearance, shape_id="0", warmup_iters=1, bench_iters=2, device="cpu"
    )
    assert perf.error is None and len(perf.samples) == 2

    w_res = estimate(mode="W_theoretical", module_path=appearance, shape_id="0", device="cpu")
    assert w_res.passed and (w_res.value or 0) > 0
    q_res = estimate(
        mode="Q_semantic_lower_bound", module_path=appearance, shape_id="0", device="cpu"
    )
    assert q_res.passed and (q_res.value or 0) > 0

    flops_res = estimate_theoretical_flops(appearance, shape_id="0", device="cpu")
    assert flops_res.passed and (flops_res.total_flops or 0) > 0


def test_v2_sdk_evaluate_shards_merge_and_abba(tmp_path: Path) -> None:
    candidate = V2_FIXTURE / "operators" / "rms_norm_bf16" / "reference.py"
    common = {
        "input": str(candidate),
        "collection": "demo_llm_h20_bf16_tp2_prefill",
        "operator": "rms_norm_bf16",
        "data_dir": str(V2_FIXTURE),
        "warmup_iters": 1,
        "bench_iters": 2,
        "skip_kernel_attribution": True,
    }
    shard0 = evaluate({**common, "output": str(tmp_path / "s0"), "shape_ids": ["0"]})
    shard1 = evaluate({**common, "output": str(tmp_path / "s1"), "shape_ids": ["1"]})
    assert shard0["shape_selection"]["partial"] is True
    assert "shape_cases.json" in shard0["shape_selection"]["source_hashes"]
    assert "collection.json" in shard0["shape_selection"]["source_hashes"]

    merged = merge_evaluation_shards([shard0, shard1], output=tmp_path / "merged.json")
    assert merged["shape_selection"]["partial"] is False
    assert merged["shape_selection"]["selected_shape_ids"] == ["0", "1"]
    assert merged["kernel"]["collection"] == "demo_llm_h20_bf16_tp2_prefill"
    assert merged["kernel"]["operator"] == "rms_norm_bf16"

    # ABBA mode on V2 (immutable mini-V2 staging preserves provenance!)
    abba = evaluate(
        {
            **common,
            "baseline_input": str(candidate),
            "output": str(tmp_path / "abba"),
            "shape_ids": ["0"],
        }
    )
    assert abba["passed"]["abba"]["status"] == "passed", abba.get("error")
    assert abba["kernel"]["collection"] == "demo_llm_h20_bf16_tp2_prefill"
    assert len(abba["abba"]["runs"]) == 4


def test_v2_sdk_rejects_conflicting_or_missing_selectors(tmp_path: Path) -> None:
    candidate = V2_FIXTURE / "operators" / "rms_norm_bf16" / "reference.py"
    with pytest.raises(AtrexConfigError, match="cannot be combined"):
        evaluate(
            {
                "input": str(candidate),
                "reference_dir": str(V1_FIXTURE),
                "collection": "demo_llm_h20_bf16_tp2_prefill",
                "operator": "rms_norm_bf16",
                "output": str(tmp_path / "out"),
            }
        )


def test_v2_ray_data_snapshot_sources_preserves_v2_layout(tmp_path: Path) -> None:
    candidate = V2_FIXTURE / "operators" / "rms_norm_bf16" / "reference.py"
    snapshot = _snapshot_sources(
        {
            "collection": "demo_llm_h20_bf16_tp2_prefill",
            "operator": "rms_norm_bf16",
            "data_dir": str(V2_FIXTURE),
            "input": str(candidate),
        }
    )
    assert (
        snapshot["paths"]["reference_dir"]
        == "reference/collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16"
    )
    assert "reference/operators/rms_norm_bf16/reference.py" in snapshot["files"]
    assert (
        "reference/collections/demo_llm_h20_bf16_tp2_prefill/collection.json" in snapshot["files"]
    )
    assert (
        "reference/collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16/shape_cases.json"
        in snapshot["files"]
    )
    # Materialize snapshot and verify resolver recognizes it as a complete V2 bundle!
    worker_root = tmp_path / "worker"
    for rel, raw in snapshot["files"].items():
        target = worker_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    worker_bundle = resolve_reference_bundle(
        reference_dir=worker_root / snapshot["paths"]["reference_dir"],
        require_files=True,
    )
    assert worker_bundle.is_v2 is True
    assert worker_bundle.collection_id == "demo_llm_h20_bf16_tp2_prefill"
    assert worker_bundle.operator_id == "rms_norm_bf16"


# ---------------------------------------------------------------------------
# 5. CLI scripts & static site extraction tests on V2
# ---------------------------------------------------------------------------


def test_v2_cli_scripts_validate_roofline_static_check_and_site_extract(tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": f"{REPO_ROOT / 'src'}:{REPO_ROOT}"}

    # validate_dataset.py
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/validate_dataset.py"),
            "--data-dir",
            str(V2_FIXTURE),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "2 collection(s)" in proc.stdout

    # roofline.py --skip-wq --no-write
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/roofline.py"),
            "--collection",
            "demo_llm_h20_bf16_tp2_prefill",
            "--operator",
            "rms_norm_bf16",
            "--data-dir",
            str(V2_FIXTURE),
            "--hardware",
            str(HARDWARE_DIR / "H20.yaml"),
            "--skip-wq",
            "--no-write",
            "--format",
            "json",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    roofline_out = json.loads(proc.stdout)
    assert len(roofline_out["shapes"]) == 2

    # static_roofline_check.py on V2 fixture and empty data/
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/static_roofline_check.py"),
            "--data-root",
            str(V2_FIXTURE),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/static_roofline_check.py"),
            "--data-root",
            str(REPO_ROOT / "data"),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    # site/scripts/extract-data.py on V2 fixture (pure stdlib check!)
    extract_env = {**os.environ, "DATA_DIR": str(V2_FIXTURE)}
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "site/scripts/extract-data.py")],
        env=extract_env,
        capture_output=True,
        text=True,
        check=True,
    )
    extracted = json.loads((REPO_ROOT / "site/src/data/operators.json").read_text(encoding="utf-8"))
    assert extracted["schema_version"] == "v2"
    assert extracted["stats"]["collections"] == 2
    assert extracted["stats"]["operators"] == 2
    assert extracted["stats"]["appearances"] == 3
    assert extracted["stats"]["shapes"] == 5

    # Restore site/src/data/operators.json to empty data/
    restore_env = {k: v for k, v in os.environ.items() if k != "DATA_DIR"}
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "site/scripts/extract-data.py")],
        env=restore_env,
        capture_output=True,
        text=True,
        check=True,
    )
