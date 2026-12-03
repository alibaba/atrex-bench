#!/usr/bin/env python3
"""Delete everything the generation-stage agent must not see.

Run it once, right after cloning, before generating:

    git clone <repo> && cd atrex-bench
    python scripts/cleanup_for_generation.py
    python scripts/run_generate.py --collection <cid> --operator <op> --backend triton

It keeps only what the agent needs to turn a reference into a kernel:
  * V2 layout: ``data/operators/<op>/{reference.py,input.py}`` and
    ``data/collections/<cid>/operators/<op>/{input.py,shape_range.json}``
  * Legacy V1 layout: ``data/<op>/{reference.py,input.py,shapes.json}``
  * ``prompt/`` templates and the minimal generation runner

Everything else — including ``shape_cases.json``, ``collection.json``,
``metadata.json``, ``roofline.json``, ``solution.py``, ``schemas/``,
``configs/``, the evaluator, ``tests/``, ``site/``, docs, and ``.git/`` — is
deleted so evaluation cases, provenance, and SOL targets cannot leak.

Destructive and irreversible. It strips its own checkout, so run it on a clone
used only for generation, never on the repo you evaluate from.
"""

from __future__ import annotations

import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# The only files that survive. Everything not matched here is deleted.
KEEP_FILES = {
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
}
KEEP_V1_OP_FILES = {"reference.py", "input.py", "shapes.json"}
KEEP_V2_SHARED_OP_FILES = {"reference.py", "input.py"}
KEEP_V2_APPEARANCE_FILES = {"input.py", "shape_range.json"}


def is_kept(rel: Path) -> bool:
    """Whether a repo-relative file path is part of the agent-visible surface."""
    parts = rel.parts
    if rel.as_posix() in KEEP_FILES:
        return True
    if parts and parts[0] == "prompt":
        return True
    if not parts or parts[0] != "data":
        return False
    # V2 shared operator definitions: data/operators/<op>/{reference.py,input.py}
    if len(parts) == 4 and parts[1] == "operators" and parts[3] in KEEP_V2_SHARED_OP_FILES:
        return True
    # V2 collection appearances: data/collections/<cid>/operators/<op>/{input.py,shape_range.json}
    # shape_cases.json, metadata.json, roofline.json, collection.json, solution.py are deleted.
    if (
        len(parts) == 6
        and parts[1] == "collections"
        and parts[3] == "operators"
        and parts[5] in KEEP_V2_APPEARANCE_FILES
    ):
        return True
    # Legacy V1 flat operator layout: data/<op>/{reference.py,input.py,shapes.json}
    return (
        len(parts) == 3
        and parts[1] not in {"operators", "collections"}
        and parts[2] in KEEP_V1_OP_FILES
    )


def main() -> None:
    deleted = kept = 0
    # Deepest paths first so directories are empty by the time we reach them.
    for path in sorted(REPO_ROOT.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        rel = path.relative_to(REPO_ROOT)
        if parts_has_git(rel):
            continue  # .git is removed wholesale below
        if path.is_symlink():
            if is_kept(rel):
                raise RuntimeError(f"Refusing to keep symlinked visible file: {rel}")
            path.unlink()
            deleted += 1
        elif path.is_dir():
            if not any(path.iterdir()):
                path.rmdir()
        elif is_kept(rel):
            kept += 1
        else:
            path.unlink()
            deleted += 1

    # Drop git history (directory, worktree file, or symlink) so deleted files
    # cannot be recovered with `git checkout` / `git show`.
    git_entry = REPO_ROOT / ".git"
    if git_entry.is_symlink() or git_entry.is_file():
        git_entry.unlink()
    elif git_entry.is_dir():
        shutil.rmtree(git_entry)
    if git_entry.exists() or git_entry.is_symlink():
        raise RuntimeError(f"Failed to remove .git entry: {git_entry}")
    print(f"cleanup: kept {kept} agent-visible files, deleted {deleted} files + .git/")


def parts_has_git(rel: Path) -> bool:
    return bool(rel.parts) and rel.parts[0] == ".git"


if __name__ == "__main__":
    main()
