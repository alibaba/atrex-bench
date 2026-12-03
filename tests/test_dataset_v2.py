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


def test_v2_requires_collection_local_input_and_rejects_shared_operator_input(
    tmp_path: Path,
) -> None:
    root = _copy_v2_fixture(tmp_path / "data")
    appearance = root / "collections/demo_llm_h20_bf16_tp2_decode/operators/rms_norm_bf16"
    shared_op = root / "operators/rms_norm_bf16"
    # Moving input.py into data/operators/<op>/ must NOT fall back and must fail validation.
    shutil.move(str(appearance / "input.py"), str(shared_op / "input.py"))

    with pytest.raises(FileNotFoundError, match="input.py"):
        resolve_reference_bundle(reference_dir=appearance, require_files=True)
    with pytest.raises(ValidationError, match="invalid_operator_source"):
        validate_dataset(root, hardware_dir=HARDWARE_DIR)

    # Removing the stray shared input.py leaves a missing collection-local input.py.
    (shared_op / "input.py").unlink()
    with pytest.raises(ValidationError, match="missing_input_generator"):
        validate_dataset(root, hardware_dir=HARDWARE_DIR)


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
    import jsonschema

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

    # Internal OSS/corporate path must be rejected (in a valid schema field like origin.notes)
    md["origin"]["notes"] = "oss://internal-bucket/private/kernel.py"
    md_path.write_text(json.dumps(md), encoding="utf-8")
    with pytest.raises(ValidationError, match="release_path_leak"):
        validate_dataset(root, hardware_dir=HARDWARE_DIR)

    # Corporate domain inside input_artifact.url must also be rejected
    md["origin"].pop("notes")
    md["cases"]["0"]["input_artifact"]["url"] = "https://gitlab.alibaba-inc.com/team/case0.pt"
    md_path.write_text(json.dumps(md), encoding="utf-8")
    with pytest.raises(ValidationError, match="release_path_leak"):
        validate_dataset(root, hardware_dir=HARDWARE_DIR)

    # Private path inside shape_cases.json must also be rejected
    md["cases"]["0"]["input_artifact"]["url"] = "https://huggingface.co/datasets/example/case0.pt"
    md_path.write_text(json.dumps(md), encoding="utf-8")
    cases_path = (
        root / "collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16/shape_cases.json"
    )
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    cases["0"]["input_kwargs"]["leak"] = "/Users/alice/private/trace.json"
    cases_path.write_text(json.dumps(cases), encoding="utf-8")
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
    col["deployment"]["hardware_profile_id"] = "NONEXISTENT_GPU_9000"
    col_path.write_text(json.dumps(col), encoding="utf-8")
    with pytest.raises(ValidationError, match="unknown_hardware_profile"):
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

    # static_roofline_check.py on V2 fixture; empty data/ requires --allow-empty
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
    empty_strict = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/static_roofline_check.py"),
            "--data-root",
            str(REPO_ROOT / "data"),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert empty_strict.returncode == 2
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/static_roofline_check.py"),
            "--data-root",
            str(REPO_ROOT / "data"),
            "--allow-empty",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    # site/scripts/extract-data.py on V2 fixture (pure stdlib check, isolated OUTPUT_PATH!)
    extracted_path = tmp_path / "operators.json"
    extract_env = {
        **os.environ,
        "DATA_DIR": str(V2_FIXTURE),
        "OUTPUT_PATH": str(extracted_path),
    }
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "site/scripts/extract-data.py")],
        env=extract_env,
        capture_output=True,
        text=True,
        check=True,
    )
    extracted = json.loads(extracted_path.read_text(encoding="utf-8"))
    assert extracted["schema_version"] == "v2"
    assert extracted["stats"]["collections"] == 2
    assert extracted["stats"]["operators"] == 2
    assert extracted["stats"]["appearances"] == 3
    assert extracted["stats"]["shapes"] == 5

    # Verify nested V2 collection & operator fields are extracted accurately (not empty/zero)
    prefill_col = next(
        c for c in extracted["collections"] if c["id"] == "demo_llm_h20_bf16_tp2_prefill"
    )
    assert prefill_col["hardware_profile_id"] == "H20"
    assert prefill_col["accelerator_count"] == 2
    assert prefill_col["serving_mode"] == "disaggregated_prefill"
    assert prefill_col["model"]["id"] == "Demo-LLM-7B"
    assert prefill_col["model"]["name"] == "Demo-LLM-7B"
    assert prefill_col["runtime"]["framework"] == "vLLM"
    assert prefill_col["runtime"]["engine"] == "vLLM"
    assert prefill_col["parallelism"] == {"tp": 2, "dp": 1, "ep": 1}
    rms_entry = next(
        op for op in prefill_col["operators"] if op["operator_id"] == "rms_norm_bf16"
    )
    assert rms_entry["weight"] == pytest.approx(0.45)
    assert rms_entry["median_sol_us"] is not None and rms_entry["median_sol_us"] > 0
    assert rms_entry["median_tprod_us"] == pytest.approx(18.0)


# ---------------------------------------------------------------------------
# 6. PR-review security, validator, evaluator, and Ray Data regressions
# ---------------------------------------------------------------------------


def test_v2_generate_kernel_prompt_hides_host_paths_and_rejects_symlinks(
    monkeypatch, tmp_path: Path
) -> None:
    root = _copy_v2_fixture(tmp_path / "data")
    appearance_dir = (
        root / "collections" / "demo_llm_h20_bf16_tp2_prefill" / "operators" / "rms_norm_bf16"
    )
    template = REPO_ROOT / "prompt" / "triton" / "generate_kernel.md"
    out_path = tmp_path / "generated_kernel.py"
    captured_prompts: list[str] = []

    def fake_run(prompt, cli, model, access=None, *, trace_path, **_kwargs):
        assert access is not None
        captured_prompts.append(prompt)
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
    assert len(captured_prompts) == 1
    assert "input/reference.py" in captured_prompts[0]
    assert str(root) not in captured_prompts[0]
    assert str(appearance_dir) not in captured_prompts[0]

    # Symlinked shape_range.json or reference.py must be rejected during staging
    outside = tmp_path / "outside.json"
    outside.write_text('{"init_kwargs": null, "input_kwargs": {}, "cross_field_invariants": []}')
    sr_path = appearance_dir / "shape_range.json"
    sr_path.unlink()
    sr_path.symlink_to(outside)
    with pytest.raises(ValueError, match="(?i)symlink"):
        with stage_generation_access(template, appearance_dir):
            pass


def test_resolver_rejects_symlinks_and_prefers_per_shape_dtype(tmp_path: Path) -> None:
    # Per-case dtype_compute takes precedence over top-level metadata dtype
    md = {
        "dtype": "fp16",
        "cases": {
            "0": {"dtype_compute": "bf16"},
            "1": {"dtype_compute": "fp8_e4m3"},
        },
    }
    assert resolve_metadata_dtype(md, shape_id="0") == "bf16"
    assert resolve_metadata_dtype(md, shape_id="1") == "fp8_e4m3"
    assert resolve_metadata_dtype(md, shape_id="missing") == "fp16"

    root = _copy_v2_fixture(tmp_path / "data")
    outside = tmp_path / "outside_ref.py"
    outside.write_text("import torch\nclass Model(torch.nn.Module):\n    pass\n", encoding="utf-8")
    ref_path = root / "operators/rms_norm_bf16/reference.py"
    ref_path.unlink()
    ref_path.symlink_to(outside)
    with pytest.raises(ValueError, match="(?i)symlink"):
        resolve_reference_bundle(
            collection="demo_llm_h20_bf16_tp2_prefill",
            operator="rms_norm_bf16",
            data_dir=root,
            require_files=True,
        )


def test_validator_invariant_dos_protection_and_negative_subscript(tmp_path: Path) -> None:
    root = _copy_v2_fixture(tmp_path / "data")
    range_path = (
        root / "collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16/shape_range.json"
    )
    sr = json.loads(range_path.read_text(encoding="utf-8"))

    # Sequence multiplication and %-formatting DoS payloads must be rejected
    for malicious in (
        "[0] * 1000000000 == []",
        "'%100000000s' % 'a' == ''",
        "1 == 1" + " and 1 == 1" * 100,
    ):
        sr["cross_field_invariants"] = [malicious]
        range_path.write_text(json.dumps(sr), encoding="utf-8")
        with pytest.raises(ValidationError, match="invalid_shape_invariant"):
            validate_dataset(root, hardware_dir=HARDWARE_DIR)

    # Negative constant subscript must be supported by the bounded AST evaluator
    sr["cross_field_invariants"] = ["[num_tokens, hidden_size][-1] == 128"]
    range_path.write_text(json.dumps(sr), encoding="utf-8")
    validate_dataset(root, hardware_dir=HARDWARE_DIR)


def test_validator_domain_strictness_roofline_and_stray_files(tmp_path: Path) -> None:
    # 1. Kwarg literally named "type" in shape_range.json must work cleanly
    root = _copy_v2_fixture(tmp_path / "data")
    op_dir = root / "collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16"
    sr_path = op_dir / "shape_range.json"
    cases_path = op_dir / "shape_cases.json"
    sr = json.loads(sr_path.read_text(encoding="utf-8"))
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    sr["input_kwargs"]["type"] = {"type": "string", "values": ["fast"]}
    for case in cases.values():
        case["input_kwargs"]["type"] = "fast"
    sr_path.write_text(json.dumps(sr), encoding="utf-8")
    cases_path.write_text(json.dumps(cases), encoding="utf-8")
    input_path = op_dir / "input.py"
    input_src = input_path.read_text(encoding="utf-8")
    input_path.write_text(
        input_src.replace(
            "def _make_inputs(num_tokens: int, hidden_size: int)",
            "def _make_inputs(num_tokens: int, hidden_size: int, type: str = 'fast')",
        ),
        encoding="utf-8",
    )
    # Also update current_case_sha256 in metadata.json so hash stays valid (or remove optional hash)
    md_path = op_dir / "metadata.json"
    md = json.loads(md_path.read_text(encoding="utf-8"))
    for case_md in md["cases"].values():
        case_md.pop("current_case_sha256", None)
    md_path.write_text(json.dumps(md), encoding="utf-8")
    validate_dataset(root, hardware_dir=HARDWARE_DIR)

    # 2. bool must NOT satisfy integer spec
    cases["0"]["input_kwargs"]["num_tokens"] = True
    cases_path.write_text(json.dumps(cases), encoding="utf-8")
    with pytest.raises(ValidationError, match="shape_outside_range"):
        validate_dataset(root, hardware_dir=HARDWARE_DIR)

    # 3. Unknown key inside typed domain spec must raise ValidationError (not TypeError)
    root2 = _copy_v2_fixture(tmp_path / "data2")
    sr2_path = (
        root2 / "collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16/shape_range.json"
    )
    sr2 = json.loads(sr2_path.read_text(encoding="utf-8"))
    sr2["input_kwargs"]["num_tokens"]["bogus_key"] = 42
    sr2_path.write_text(json.dumps(sr2), encoding="utf-8")
    with pytest.raises(ValidationError, match="invalid_shape_range"):
        validate_dataset(root2, hardware_dir=HARDWARE_DIR)

    # 4. Negative SOL_time_ms and bad bottleneck in roofline.json must fail
    root3 = _copy_v2_fixture(tmp_path / "data3")
    rf_path = (
        root3 / "collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16/roofline.json"
    )
    rf = json.loads(rf_path.read_text(encoding="utf-8"))
    rf["shapes"]["0"]["SOL_time_ms"]["H20"] = -0.1
    rf_path.write_text(json.dumps(rf), encoding="utf-8")
    with pytest.raises(ValidationError, match="invalid_roofline"):
        validate_dataset(root3, hardware_dir=HARDWARE_DIR)

    rf["shapes"]["0"]["SOL_time_ms"]["H20"] = 2.112e-06
    rf["shapes"]["0"]["bottleneck"] = "bogus"
    rf_path.write_text(json.dumps(rf), encoding="utf-8")
    with pytest.raises(ValidationError, match="invalid_roofline"):
        validate_dataset(root3, hardware_dir=HARDWARE_DIR)

    # 5. Stray file under operators/ and missing hardware_dir must fail explicitly
    root4 = _copy_v2_fixture(tmp_path / "data4")
    (root4 / "operators" / "stray.txt").write_text("stray", encoding="utf-8")
    with pytest.raises(ValidationError, match="unexpected non-directory entries"):
        validate_dataset(root4, hardware_dir=HARDWARE_DIR)
    (root4 / "operators" / "stray.txt").unlink()
    with pytest.raises(ValidationError, match="hardware_dir|hardware profile"):
        validate_dataset(root4, hardware_dir=tmp_path / "no_such_hw_dir")


def test_static_roofline_check_v2_flat_production_performance(tmp_path: Path) -> None:
    root = _copy_v2_fixture(tmp_path / "data")
    md_path = (
        root / "collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16/metadata.json"
    )
    md = json.loads(md_path.read_text(encoding="utf-8"))
    # Flat production_performance without outer hardware key must resolve via
    # collection.json -> deployment.hardware_profile_id == "H20".
    md["cases"]["0"]["production_performance"] = {"performance_us": 12.5}
    md_path.write_text(json.dumps(md), encoding="utf-8")

    env = {**os.environ, "PYTHONPATH": f"{REPO_ROOT / 'src'}:{REPO_ROOT}"}
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/static_roofline_check.py"),
            "--data-root",
            str(root),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    # If flat T_Prod < T_SOL("H20") (0.002112 us), static check MUST flag H20 SOL > T_Prod!
    md["cases"]["0"]["production_performance"] = {"performance_us": 0.0001}
    md_path.write_text(json.dumps(md), encoding="utf-8")
    proc_warn = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/static_roofline_check.py"),
            "--data-root",
            str(root),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert "SOL_EXCEEDS_PRODUCTION" in proc_warn.stdout
    assert "H20" in proc_warn.stdout


def test_estimate_q_profiled_impl_inspects_candidate_not_reference(tmp_path: Path) -> None:
    appearance = (
        V2_FIXTURE / "collections" / "demo_llm_h20_bf16_tp2_prefill" / "operators" / "rms_norm_bf16"
    )
    candidate = tmp_path / "candidate.py"
    candidate.write_text(
        "import torch\n"
        "import torch.nn as nn\n"
        "class Model(nn.Module):\n"
        "    def __init__(self, eps=1e-6):\n"
        "        super().__init__()\n"
        "        self.eps = eps\n"
        "    def forward(self, x, weight):\n"
        "        return x * weight\n",
        encoding="utf-8",
    )
    ref_q = estimate(
        mode="Q_profiled_impl",
        module_path=appearance,
        shape_id="0",
        device="cpu",
    )
    cand_q = estimate(
        mode="Q_profiled_impl",
        module_path=candidate,
        semantic_source_path=appearance,
        shape_id="0",
        device="cpu",
    )
    assert ref_q.passed and cand_q.passed
    assert cand_q.value != ref_q.value


def test_ray_data_worker_path_safety_and_driver_snapshot_allowlist(tmp_path: Path) -> None:
    from atrex_bench.ray_data import _safe_bundle_relative_path

    worker_root = tmp_path / "worker"
    worker_root.mkdir()
    assert _safe_bundle_relative_path(worker_root, "reference/a.py") == (
        worker_root / "reference/a.py"
    ).resolve()
    for bad in ("../escape.py", "/etc/passwd", "a/../../escape.py", "bad\x00path"):
        with pytest.raises(ValueError):
            _safe_bundle_relative_path(worker_root, bad)

    # Driver snapshot excludes solution.py and stray files, and rejects symlinks
    root = _copy_v2_fixture(tmp_path / "data")
    app = root / "collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16"
    (app / "solution.py").write_text("# secret solution\n", encoding="utf-8")
    (app / "notes.txt").write_text("stray", encoding="utf-8")
    candidate = root / "operators/rms_norm_bf16/reference.py"

    snapshot = _snapshot_sources(
        {
            "collection": "demo_llm_h20_bf16_tp2_prefill",
            "operator": "rms_norm_bf16",
            "data_dir": str(root),
            "input": str(candidate),
        }
    )
    assert not any(k.endswith("solution.py") or k.endswith("notes.txt") for k in snapshot["files"])

    outside = tmp_path / "outside_input.py"
    outside.write_text("def _make_inputs(**kwargs): return {}\n", encoding="utf-8")
    (app / "input.py").unlink()
    (app / "input.py").symlink_to(outside)
    with pytest.raises(ValueError, match="(?i)symlink"):
        _snapshot_sources(
            {
                "collection": "demo_llm_h20_bf16_tp2_prefill",
                "operator": "rms_norm_bf16",
                "data_dir": str(root),
                "input": str(candidate),
            }
        )


# ---------------------------------------------------------------------------
# 7. PR #26 external-review regression tests
# ---------------------------------------------------------------------------


def test_stage_generation_access_blocks_hidden_files_via_stage_paths(tmp_path: Path) -> None:
    appearance_dir = (
        V2_FIXTURE / "collections" / "demo_llm_h20_bf16_tp2_prefill" / "operators" / "rms_norm_bf16"
    )
    template = REPO_ROOT / "prompt" / "triton" / "generate_kernel.md"

    # Passing a V2 appearance dir or individual hidden files via stage_paths must fail closed
    for forbidden_target in (
        appearance_dir,
        appearance_dir / "shape_cases.json",
        appearance_dir / "metadata.json",
        V2_FIXTURE / "collections" / "demo_llm_h20_bf16_tp2_prefill" / "collection.json",
    ):
        with pytest.raises(ValueError, match="hidden benchmark file"):
            with stage_generation_access(
                template, appearance_dir, stage_paths=[forbidden_target]
            ):
                pass

    fake_git = tmp_path / "repo" / ".git"
    fake_git.mkdir(parents=True)
    (fake_git / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    with pytest.raises(ValueError, match="restricted directory"):
        with stage_generation_access(template, appearance_dir, stage_paths=[tmp_path / "repo"]):
            pass


def test_v2_evaluation_archive_is_self_contained_and_replayable(tmp_path: Path) -> None:
    root = _copy_v2_fixture(tmp_path / "source_data")
    candidate = root / "operators" / "rms_norm_bf16" / "reference.py"
    out_first = tmp_path / "run1"
    first = evaluate(
        {
            "input": str(candidate),
            "collection": "demo_llm_h20_bf16_tp2_prefill",
            "operator": "rms_norm_bf16",
            "data_dir": str(root),
            "output": str(out_first),
            "shape_ids": ["0"],
            "warmup_iters": 1,
            "bench_iters": 2,
            "skip_kernel_attribution": True,
        }
    )
    assert first["passed"]["correctness"]["0"]["status"] == "passed"
    assert first["error"] is None

    manifests = list(out_first.rglob("staging_manifest.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    archived_ref = Path(manifest["archived_reference_dir"])
    archived_cand = manifests[0].parent / "candidate.py"
    assert archived_ref.is_dir() and is_v2_appearance_dir(archived_ref)

    # Delete the original dataset tree completely; replay from archive alone must succeed
    shutil.rmtree(root)
    replayed = evaluate(
        {
            "input": str(archived_cand),
            "reference_dir": str(archived_ref),
            "output": str(tmp_path / "run2"),
            "shape_ids": ["0"],
            "warmup_iters": 1,
            "bench_iters": 2,
            "skip_kernel_attribution": True,
        }
    )
    assert replayed["passed"]["correctness"]["0"]["status"] == "passed"
    assert replayed["error"] is None
    assert replayed["kernel"]["collection"] == "demo_llm_h20_bf16_tp2_prefill"
    assert replayed["kernel"]["operator"] == "rms_norm_bf16"


def test_roofline_analytic_overrides_match_v2_dtype_suffixed_ids() -> None:
    from scripts import roofline as roofline_cli

    assert roofline_cli._canonical_override_op_name("fused_moe_bf16") == "fused_moe"
    assert (
        roofline_cli._canonical_override_op_name("fp8_blockscale_fused_moe_fp8_e4m3")
        == "fp8_blockscale_fused_moe"
    )
    assert (
        roofline_cli._canonical_override_op_name("chunk_gated_delta_rule_state_bf16")
        == "chunk_gated_delta_rule_state"
    )
    sample_moe = {
        "input_kwargs": {
            "num_tokens": 16,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_experts": 8,
            "top_k": 2,
        }
    }
    assert roofline_cli._operator_static_q_override("fused_moe_bf16", sample_moe) == (
        roofline_cli._operator_static_q_override("fused_moe", sample_moe)
    )


def test_validator_malformed_types_deep_json_and_parser_overflow(tmp_path: Path) -> None:
    # 1. Unhashable JSON lists at all 5 membership-check sites must raise ValidationError
    # (a) collection.stage
    r = _copy_v2_fixture(tmp_path / "m1")
    p = r / "collections/demo_llm_h20_bf16_tp2_prefill/collection.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["stage"] = ["prefill"]
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValidationError, match="invalid_collection"):
        validate_dataset(r, hardware_dir=HARDWARE_DIR)

    # (b) shape_range type
    r = _copy_v2_fixture(tmp_path / "m2")
    p = r / "collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16/shape_range.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["input_kwargs"]["num_tokens"]["type"] = ["integer"]
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValidationError, match="invalid_shape_range"):
        validate_dataset(r, hardware_dir=HARDWARE_DIR)

    # (c) metadata.schema_version & (d) input_device_policy
    r = _copy_v2_fixture(tmp_path / "m3")
    p = r / "collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16/metadata.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["schema_version"] = []
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValidationError, match="invalid_metadata"):
        validate_dataset(r, hardware_dir=HARDWARE_DIR)
    d["schema_version"] = "atrex.collection_operator_metadata.v2"
    d["benchmark_contract"]["input_device_policy"] = []
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValidationError, match="invalid_input_device_policy"):
        validate_dataset(r, hardware_dir=HARDWARE_DIR)

    # (e) roofline.bottleneck
    r = _copy_v2_fixture(tmp_path / "m4")
    p = r / "collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16/roofline.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["shapes"]["0"]["bottleneck"] = ["memory"]
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValidationError, match="invalid_roofline"):
        validate_dataset(r, hardware_dir=HARDWARE_DIR)

    # 2. Deeply nested JSON must raise ValidationError, not RecursionError
    r = _copy_v2_fixture(tmp_path / "m5")
    p = r / "collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16/shape_cases.json"
    deep_json = (
        '{"0": {"init_kwargs": null, "input_kwargs": {"x": '
        + "[" * 200
        + "1"
        + "]" * 200
        + "}}}"
    )
    p.write_text(deep_json, encoding="utf-8")
    with pytest.raises(ValidationError, match="invalid_json"):
        validate_dataset(r, hardware_dir=HARDWARE_DIR)

    # 3. Deep unary-op overflow in reference.py must raise ValidationError, not MemoryError
    r = _copy_v2_fixture(tmp_path / "m6")
    ref_p = r / "operators/rms_norm_bf16/reference.py"
    ref_p.write_text(
        "class Model:\n    def forward(self, x):\n        return " + "-" * 200000 + "1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="invalid_operator_source"):
        validate_dataset(r, hardware_dir=HARDWARE_DIR)


def test_validator_leak_detection_private_ips_paths_and_public_citations(tmp_path: Path) -> None:
    root = _copy_v2_fixture(tmp_path / "data")
    md_path = (
        root / "collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16/metadata.json"
    )
    md = json.loads(md_path.read_text(encoding="utf-8"))

    # Legitimate public https citations & non-IP version strings must be accepted
    md["description"] = "RMSNorm; see https://arxiv.org/abs/1910.07467 (v1.10.0.0.1)"
    md_path.write_text(json.dumps(md), encoding="utf-8")
    validate_dataset(root, hardware_dir=HARDWARE_DIR)

    # Private RFC1918 (172.16/12), IPv6 loopback, flag-prefixed path, UNC path, and query-param leak
    for leaked in (
        "fetched from 172.16.5.4 internally",
        "local ipv6 ::1 endpoint",
        "--config=/etc/passwd",
        r"\\fileserver\share\dump.bin",
        "see https://huggingface.co/x?u=https://evil.alibaba-inc.com",
    ):
        md["description"] = leaked
        md_path.write_text(json.dumps(md), encoding="utf-8")
        with pytest.raises(ValidationError, match="release_path_leak"):
            validate_dataset(root, hardware_dir=HARDWARE_DIR)


def test_validator_ast_contracts_fail_closed_and_detect_richer_mutations(tmp_path: Path) -> None:
    # 1. Local dict variable `kw = {...}; return kw` with wrong key is caught
    root = _copy_v2_fixture(tmp_path / "ast1")
    op_dir = root / "collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16"
    (op_dir / "input.py").write_text(
        "import torch\n"
        "def _make_inputs(num_tokens: int, hidden_size: int):\n"
        "    kw = {\n"
        "        'x': torch.zeros((num_tokens, hidden_size)),\n"
        "        'WRONG': torch.zeros((hidden_size,)),\n"
        "    }\n"
        "    return kw\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="abi_incompatible_false_sharing"):
        validate_dataset(root, hardware_dir=HARDWARE_DIR)

    # 2. Non-statically-determinable return fails closed
    (op_dir / "input.py").write_text(
        "def _make_inputs(num_tokens: int, hidden_size: int):\n"
        "    return helper(num_tokens, hidden_size)\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="unverifiable_input_contract"):
        validate_dataset(root, hardware_dir=HARDWARE_DIR)

    # 3. Container method, del, and 1-hop local helper mutations are all detected
    init_hdr = "class Model:\n    def __init__(self, eps=1e-6):\n        self.eps = eps\n"
    for idx, body in enumerate(
        (
            init_hdr + "    def forward(self, x, weight):\n        x.append(1)\n        return x\n",
            init_hdr + "    def forward(self, x, weight):\n        del x[0]\n        return x\n",
            "def _mutate(t):\n    t.add_(1)\n"
            + init_hdr
            + "    def forward(self, x, weight):\n        _mutate(x)\n        return x\n",
        )
    ):
        r = _copy_v2_fixture(tmp_path / f"mut{idx}")
        (r / "operators/rms_norm_bf16/reference.py").write_text(body, encoding="utf-8")
        with pytest.raises(ValidationError, match="missing_mutation_contract"):
            validate_dataset(r, hardware_dir=HARDWARE_DIR)


def test_validator_floor_div_large_len_object_spec_yml_hw_and_numeric_twins(tmp_path: Path) -> None:
    # 1. FloorDiv (//) + large read-only len() + {"type": "object"} without properties
    root = _copy_v2_fixture(tmp_path / "edge1")
    op_dir = root / "collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16"
    sr_path = op_dir / "shape_range.json"
    cases_path = op_dir / "shape_cases.json"
    md_path = op_dir / "metadata.json"
    (op_dir / "input.py").write_text(
        "import torch\n"
        "def _make_inputs(num_tokens: int, hidden_size: int, meta: dict, ids: list):\n"
        "    return {\n"
        "        'x': torch.zeros((num_tokens, hidden_size)),\n"
        "        'weight': torch.zeros((hidden_size,)),\n"
        "    }\n",
        encoding="utf-8",
    )
    sr = {
        "init_kwargs": {"eps": 1e-06},
        "input_kwargs": {
            "num_tokens": {"type": "integer", "min": 16, "max": 4096},
            "hidden_size": 128,
            "meta": {"type": "object"},
            "ids": {"type": "array", "items": {"type": "integer"}},
        },
        "cross_field_invariants": [
            "hidden_size // 2 == 64",
            "len(ids) == 12000",
        ],
    }
    cases = {
        "0": {
            "init_kwargs": {"eps": 1e-06},
            "input_kwargs": {"num_tokens": 16, "hidden_size": 128, "meta": {}, "ids": [0] * 12000},
        },
        "1": {
            "init_kwargs": {"eps": 1e-06},
            "input_kwargs": {
                "num_tokens": 64,
                "hidden_size": 128,
                "meta": {"a": 1},
                "ids": [1] * 12000,
            },
        },
    }
    sr_path.write_text(json.dumps(sr), encoding="utf-8")
    cases_path.write_text(json.dumps(cases), encoding="utf-8")
    md = json.loads(md_path.read_text(encoding="utf-8"))
    for cm in md["cases"].values():
        cm.pop("current_case_sha256", None)
    md_path.write_text(json.dumps(md), encoding="utf-8")
    validate_dataset(root, hardware_dir=HARDWARE_DIR)

    # Allocating sorted() on 12,000 items is STILL capped
    sr["cross_field_invariants"] = ["len(sorted(ids)) == 12000"]
    sr_path.write_text(json.dumps(sr), encoding="utf-8")
    with pytest.raises(ValidationError, match="collection size exceeds invariant limit"):
        validate_dataset(root, hardware_dir=HARDWARE_DIR)

    # 2. Numeric duplicate twins (16 vs 16.0) must be caught as duplicate_shape_case
    root2 = _copy_v2_fixture(tmp_path / "twins")
    op2 = root2 / "collections/demo_llm_h20_bf16_tp2_prefill/operators/rms_norm_bf16"
    sr2 = json.loads((op2 / "shape_range.json").read_text(encoding="utf-8"))
    sr2["input_kwargs"]["num_tokens"]["type"] = "number"
    (op2 / "shape_range.json").write_text(json.dumps(sr2), encoding="utf-8")
    c2 = json.loads((op2 / "shape_cases.json").read_text(encoding="utf-8"))
    c2["1"]["input_kwargs"]["num_tokens"] = 16.0
    (op2 / "shape_cases.json").write_text(json.dumps(c2), encoding="utf-8")
    with pytest.raises(ValidationError, match="duplicate_shape_case"):
        validate_dataset(root2, hardware_dir=HARDWARE_DIR)

    # 3. .yml hardware profile supported & corrupt YAML fails loudly
    hw_dir = tmp_path / "hw"
    hw_dir.mkdir()
    (hw_dir / "H20.yml").write_text("hardware:\n  name: H20\n", encoding="utf-8")
    validate_dataset(V2_FIXTURE, hardware_dir=hw_dir)
    (hw_dir / "broken.yaml").write_text(":\n  - [unclosed", encoding="utf-8")
    with pytest.raises(ValidationError, match="invalid_hardware_profile"):
        validate_dataset(V2_FIXTURE, hardware_dir=hw_dir)


def test_v1_symlink_backward_compat_layout_detection_dtype_and_data_dir_rejection(
    tmp_path: Path,
) -> None:
    # 1. V1 bundle with internal symlink continues to work (backward compat)
    v1_copy = tmp_path / "v1_symlink_op"
    shutil.copytree(V1_FIXTURE, v1_copy)
    real_inp = v1_copy / "real_input.py"
    shutil.move(str(v1_copy / "input.py"), str(real_inp))
    (v1_copy / "input.py").symlink_to(real_inp.name)
    bundle = resolve_reference_bundle(reference_dir=v1_copy, require_files=True)
    assert bundle.is_v2 is False and bundle.input_path.is_file()
    snap = _snapshot_sources(
        {"reference_dir": str(v1_copy), "input": str(v1_copy / "reference.py")}
    )
    assert any(k.endswith("/input.py") for k in snap["files"])

    # 2. Mixed V1 root with stray operators/ dir detects as V1; populated V2 + V1 warns
    mixed_v1 = tmp_path / "mixed_v1"
    shutil.copytree(V1_FIXTURE, mixed_v1 / "gemm")
    (mixed_v1 / "operators").mkdir()
    assert detect_dataset_layout(mixed_v1) == "v1"

    mixed_v2 = _copy_v2_fixture(tmp_path / "mixed_v2")
    shutil.copytree(V1_FIXTURE, mixed_v2 / "gemm")
    with pytest.warns(UserWarning, match="Mixed dataset root"):
        assert detect_dataset_layout(mixed_v2) == "v2"

    # 3. resolve_metadata_dtype uses selected shape_ids and "mixed" (never "+" join)
    md_multi = {"cases": {"0": {"dtype_compute": "bf16"}, "1": {"dtype_compute": "fp32"}}}
    assert resolve_metadata_dtype(md_multi, shape_ids=["0"]) == "bf16"
    assert resolve_metadata_dtype(md_multi, shape_ids=["0", "1"]) == "mixed"
    assert resolve_metadata_dtype(md_multi) == "mixed"

    # 4. --data-dir / data_dir rejected when paired with reference_dir
    with pytest.raises(ValueError, match="data_dir cannot be combined"):
        resolve_reference_bundle(reference_dir=V1_FIXTURE, data_dir=tmp_path)
    with pytest.raises(AtrexConfigError, match="data_dir"):
        evaluate(
            {
                "input": str(V1_FIXTURE / "reference.py"),
                "reference_dir": str(V1_FIXTURE),
                "data_dir": str(tmp_path / "nonexistent"),
                "output": str(tmp_path / "out_err"),
            }
        )

    # 5. Corrupt collection.json in static_roofline_check.py records an ERROR issue
    bad_v2 = _copy_v2_fixture(tmp_path / "bad_col_json")
    (bad_v2 / "collections/demo_llm_h20_bf16_tp2_prefill/collection.json").write_text(
        "{not valid json", encoding="utf-8"
    )
    env = {**os.environ, "PYTHONPATH": f"{REPO_ROOT / 'src'}:{REPO_ROOT}"}
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/static_roofline_check.py"),
            "--data-root",
            str(bad_v2),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "INVALID_COLLECTION_MANIFEST" in proc.stdout
