"""Tests for scripts/cleanup_for_generation.py — the generation-stage stripper.

The tests build a throwaway fake repo under ``tmp_path``; the real checkout is
never touched.
"""

from pathlib import Path

import pytest

from scripts import cleanup_for_generation as clean
from scripts.cleanup_for_generation import is_kept

KEEP_PATHS = [
    "pyproject.toml",
    "LICENSE",
    "NOTICE",
    "scripts/run_generate.py",
    "scripts/view_trace.py",
    "scripts/cleanup_for_generation.py",
    "src/atrex_bench/__init__.py",
    "src/atrex_bench/dataset/__init__.py",
    "src/atrex_bench/dataset/resolver.py",
    "src/atrex_bench/generate.py",
    "src/atrex_bench/utils.py",
    "prompt/triton/generate_kernel.md",
    "prompt/flydsl/constraints.md",
    # Legacy V1 flat layout
    "data/fused_moe/reference.py",
    "data/fused_moe/input.py",
    "data/fused_moe/shapes.json",
    # V2 Operator + Collection visible surface
    "data/operators/rms_norm_bf16/reference.py",
    "data/collections/demo_prefill/operators/rms_norm_bf16/input.py",
    "data/collections/demo_prefill/operators/rms_norm_bf16/shape_range.json",
]

DELETE_PATHS = [
    "data/fused_moe/metadata.json",
    "data/fused_moe/roofline.json",
    "data/README.md",
    "data/operator_importance.json",
    # V2 hidden / non-agent-visible files (shape_cases.json & collection.json must be deleted;
    # data/operators/<op>/ only keeps reference.py)
    "data/operators/rms_norm_bf16/input.py",
    "data/collections/demo_prefill/collection.json",
    "data/collections/demo_prefill/operators/rms_norm_bf16/shape_cases.json",
    "data/collections/demo_prefill/operators/rms_norm_bf16/metadata.json",
    "data/collections/demo_prefill/operators/rms_norm_bf16/roofline.json",
    "data/collections/demo_prefill/operators/rms_norm_bf16/solution.py",
    "schemas/collection.schema.json",
    "src/atrex_bench/dataset/validation.py",
    "src/atrex_bench/sdk.py",
    "src/atrex_bench/shards.py",
    "scripts/run_eval.py",
    "scripts/validate_dataset.py",
    "scripts/roofline.py",
    "src/atrex_bench/eval/__init__.py",
    "src/atrex_bench/eval/roofline.py",
    "tests/test_eval.py",
    "tests/fixtures/references/atrex_001/reference.py",
    "configs/hardware/XPU-A.yaml",
    "site/package.json",
    "docker/Dockerfile.rocm",
    "README.md",
    ".dockerignore",
]


def _write(path: Path, text: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_fake_repo(root: Path) -> None:
    for rel in KEEP_PATHS + DELETE_PATHS:
        _write(root / rel)
    _write(root / ".git" / "config")  # fake history — must be removed


@pytest.mark.parametrize("rel", KEEP_PATHS)
def test_is_kept_true_for_visible_surface(rel: str) -> None:
    assert is_kept(Path(rel)) is True


@pytest.mark.parametrize("rel", DELETE_PATHS)
def test_is_kept_false_for_hidden_surface(rel: str) -> None:
    assert is_kept(Path(rel)) is False


def test_main_strips_to_visible_surface(tmp_path: Path, monkeypatch) -> None:
    _make_fake_repo(tmp_path)
    monkeypatch.setattr(clean, "REPO_ROOT", tmp_path)

    clean.main()

    for rel in KEEP_PATHS:
        assert (tmp_path / rel).exists(), f"keep file removed: {rel}"
    for rel in DELETE_PATHS:
        assert not (tmp_path / rel).exists(), f"delete file survived: {rel}"

    # Emptied directories are pruned; .git is gone; data/<op> keeps its files.
    assert not (tmp_path / ".git").exists()
    assert not (tmp_path / "configs").exists()
    assert not (tmp_path / "tests").exists()
    assert not (tmp_path / "site").exists()
    assert not (tmp_path / "src/atrex_bench/eval").exists()
    assert not (tmp_path / "schemas").exists()
    assert (tmp_path / "data/fused_moe/reference.py").exists()
    assert (tmp_path / "data/operators/rms_norm_bf16/reference.py").exists()
    v2_app = tmp_path / "data/collections/demo_prefill/operators/rms_norm_bf16"
    assert (v2_app / "shape_range.json").exists()
    assert not (tmp_path / "data/collections/demo_prefill/collection.json").exists()
    assert not (v2_app / "shape_cases.json").exists()


def test_stripped_v2_checkout_still_imports_and_discovers_appearances(tmp_path: Path) -> None:
    """After cleanup_for_generation.py strips eval/sdk/collection.json, generation still works."""
    import shutil
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    stripped = tmp_path / "stripped"
    for rel in (
        "scripts/cleanup_for_generation.py",
        "scripts/run_generate.py",
        "src/atrex_bench/__init__.py",
        "src/atrex_bench/dataset/__init__.py",
        "src/atrex_bench/dataset/resolver.py",
        "src/atrex_bench/dataset/validation.py",
        "src/atrex_bench/generate.py",
        "src/atrex_bench/utils.py",
        "src/atrex_bench/sdk.py",
        "prompt/triton/generate_kernel.md",
        "prompt/triton/constraints.md",
    ):
        dst = stripped / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo_root / rel, dst)
    shutil.copytree(repo_root / "tests/fixtures/v2_dataset", stripped / "data")

    cleanup_proc = subprocess.run(
        [sys.executable, str(stripped / "scripts/cleanup_for_generation.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "cleanup:" in cleanup_proc.stdout
    col_dir = stripped / "data/collections/demo_llm_h20_bf16_tp2_prefill"
    assert not (col_dir / "collection.json").exists()
    assert not (col_dir / "operators/rms_norm_bf16/shape_cases.json").exists()
    assert not (stripped / "src/atrex_bench/sdk.py").exists()

    # Running run_generate.py --dry-run in the stripped checkout must succeed cleanly.
    env = {"PYTHONPATH": f"{stripped / 'src'}:{stripped}"}
    gen_proc = subprocess.run(
        [
            sys.executable,
            str(stripped / "scripts/run_generate.py"),
            "--collection",
            "demo_llm_h20_bf16_tp2_prefill",
            "--operator",
            "rms_norm_bf16",
            "--data-dir",
            str(stripped / "data"),
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "input/reference.py" in gen_proc.stdout
    assert str(stripped) not in gen_proc.stdout


def test_main_removes_git_worktree_file_and_unlinks_nonkept_symlinks(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "repo"
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_secret = outside / "secret.txt"
    outside_secret.write_text("top-secret", encoding="utf-8")
    outside_dir = outside / "secret_dir"
    outside_dir.mkdir()
    outside_dir_file = outside_dir / "keep.txt"
    outside_dir_file.write_text("do-not-delete", encoding="utf-8")

    _make_fake_repo(repo)
    # Replace .git directory with a git worktree-style .git regular file.
    import shutil

    shutil.rmtree(repo / ".git")
    (repo / ".git").write_text("gitdir: /outside/repo/.git/worktrees/w1\n", encoding="utf-8")

    # Add non-kept file and directory symlinks pointing outside the repo.
    (repo / "data/collections/demo_prefill/operators/rms_norm_bf16/leak.json").symlink_to(
        outside_secret
    )
    (repo / "leak_dir").symlink_to(outside_dir)

    monkeypatch.setattr(clean, "REPO_ROOT", repo)
    clean.main()

    assert not (repo / ".git").exists()
    assert not (repo / "leak_dir").is_symlink() and not (repo / "leak_dir").exists()
    assert not (
        repo / "data/collections/demo_prefill/operators/rms_norm_bf16/leak.json"
    ).is_symlink()
    # Symlink targets outside the repo must remain untouched.
    assert outside_secret.read_text(encoding="utf-8") == "top-secret"
    assert outside_dir_file.read_text(encoding="utf-8") == "do-not-delete"


def test_main_refuses_symlinked_kept_visible_path(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "repo"
    outside = tmp_path / "outside_ref.py"
    outside.write_text("# escaped\n", encoding="utf-8")

    _make_fake_repo(repo)
    kept_ref = repo / "data/operators/rms_norm_bf16/reference.py"
    kept_ref.unlink()
    kept_ref.symlink_to(outside)

    monkeypatch.setattr(clean, "REPO_ROOT", repo)
    with pytest.raises(RuntimeError, match="symlink"):
        clean.main()
    # .git must be removed BEFORE the walk so an aborted cleanup fails closed.
    assert not (repo / ".git").exists(), ".git must not survive an aborted cleanup"


def test_main_strips_nested_git_under_prompt(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "repo"
    _make_fake_repo(repo)
    nested_git = repo / "prompt/vendored/.git/config"
    _write(nested_git, "[core]\n")
    assert is_kept(Path("prompt/vendored/.git/config")) is False

    monkeypatch.setattr(clean, "REPO_ROOT", repo)
    clean.main()

    assert not (repo / "prompt/vendored/.git").exists()
    assert not nested_git.exists()
