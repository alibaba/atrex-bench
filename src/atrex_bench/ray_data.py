"""Optional Ray Data distribution; the local evaluator remains the GPU harness."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

RAY_DATA_DISTRIBUTION_SCHEMA_VERSION = "v1"
_DIRECTORY_CLEANUP_DELAY_S = 6
_ACTOR_TERMINATION_TIMEOUT_S = 10
_ACTOR_TERMINATION_POLL_S = 0.05

_DISTRIBUTION_KEYS = {
    "distribution",
    "ray_max_workers",
    "ray_shapes_per_shard",
    "ray_resources",
    "ray_node_selector",
    "ray_namespace",
    "ray_max_shard_retries",
}
_ADJACENT_SUFFIXES = {
    ".py",
    ".json",
    ".yaml",
    ".yml",
    ".txt",
    ".cu",
    ".cuh",
    ".cpp",
    ".cc",
    ".h",
    ".hpp",
}


def validate_distribution(config):
    """Validate execution options without importing or connecting to Ray."""
    from atrex_bench import AtrexConfigError

    mode = config.get("distribution", "local")
    if mode not in {"local", "ray_data"}:
        raise AtrexConfigError("distribution must be local or ray_data")
    for key in ("ray_max_workers", "ray_shapes_per_shard"):
        value = config.get(key, 1)
        if type(value) is not int or value < 1:
            raise AtrexConfigError(f"{key} must be a positive integer")
    retries = config.get("ray_max_shard_retries", 3)
    if type(retries) is not int or not 0 <= retries <= 3:
        raise AtrexConfigError("ray_max_shard_retries must be an integer from 0 to 3")
    resources = config.get("ray_resources", {})
    selector = config.get("ray_node_selector", {})
    if not isinstance(resources, dict) or any(
        not isinstance(k, str)
        or not k
        or isinstance(v, bool)
        or not isinstance(v, (int, float))
        or not 0 < v < float("inf")
        or k in {"CPU", "GPU"}
        for k, v in resources.items()
    ):
        raise AtrexConfigError("ray_resources must map custom resource names to positive numbers")
    if not isinstance(selector, dict) or any(
        not isinstance(k, str) or not k or not isinstance(v, str) or not v
        for k, v in selector.items()
    ):
        raise AtrexConfigError("ray_node_selector must map label names to non-empty strings")
    namespace = config.get("ray_namespace")
    if namespace is not None and (not isinstance(namespace, str) or not namespace.strip()):
        raise AtrexConfigError("ray_namespace must be a non-empty string")
    if mode == "ray_data" and os.name != "posix":
        raise AtrexConfigError("ray_data distribution requires POSIX workers")
    if mode == "ray_data" and config.get("clock_lock_device") is not None:
        raise AtrexConfigError("ray_data selects each Ray-assigned GPU; omit clock_lock_device")
    if mode == "ray_data" and config.get("checkpoint_dir") is not None:
        if Path(config["checkpoint_dir"]).is_absolute():
            raise AtrexConfigError("ray_data requires a relative worker-local checkpoint_dir")
    return mode


def _check_ray_version(ray):
    if tuple(int(part) for part in ray.__version__.split(".")[:2]) not in {
        (2, 54),
        (2, 55),
        (2, 56),
    }:
        raise ValueError("ray_data requires ray[data]>=2.54,<2.57 on driver and workers")


def _safe_bundle_relative_path(root: Path, rel_path: str) -> Path:
    """Resolve *rel_path* strictly inside *root*, rejecting traversal/absolute paths."""
    if not isinstance(rel_path, str) or not rel_path or "\x00" in rel_path:
        raise ValueError(f"Invalid snapshot relative path: {rel_path!r}")
    candidate = Path(rel_path)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"Unsafe snapshot path outside worker root: {rel_path!r}")
    root_resolved = root.resolve()
    target = (root_resolved / candidate).resolve()
    if not target.is_relative_to(root_resolved):
        raise ValueError(f"Snapshot path escapes worker root: {rel_path!r}")
    return target


def _snapshot_sources(config):
    """Snapshot declared sources and the evaluator; do not ship native site-packages."""
    from atrex_bench.dataset.resolver import resolve_reference_bundle

    files, paths, python_dirs = {}, {}, []

    def add(source: Path, destination: str, *, expected_root: Path | None = None):
        if source.is_symlink():
            raise ValueError(f"Refusing to snapshot symlink: {source}")
        if expected_root is not None and not source.resolve().is_relative_to(
            expected_root.resolve()
        ):
            raise ValueError(f"Snapshot source escapes {expected_root}: {source}")
        files[destination] = source.read_bytes()

    ref_bundle = resolve_reference_bundle(
        reference_dir=Path(config["reference_dir"]) if config.get("reference_dir") else None,
        data_dir=Path(config["data_dir"]) if config.get("data_dir") else None,
        collection=config.get("collection"),
        operator=config.get("operator"),
        require_files=True,
    )
    if ref_bundle.is_v2:
        if ref_bundle.collection_id is None or ref_bundle.data_root is None:
            raise ValueError("Resolved V2 bundle missing collection_id or data_root")
        shared_op_dir = ref_bundle.data_root / "operators" / ref_bundle.operator_id
        shared_dest = f"reference/operators/{ref_bundle.operator_id}"
        appearance_dest = (
            f"reference/collections/{ref_bundle.collection_id}"
            f"/operators/{ref_bundle.operator_id}"
        )
        paths["reference_dir"] = appearance_dest
        python_dirs.extend([appearance_dest, shared_dest])
        for name in ("reference.py", "input.py"):
            source = shared_op_dir / name
            if source.is_symlink():
                raise ValueError(f"Refusing to snapshot symlink: {source}")
            if source.is_file():
                add(source, f"{shared_dest}/{name}", expected_root=ref_bundle.data_root)
        if ref_bundle.collection_path is not None and ref_bundle.collection_path.is_file():
            add(
                ref_bundle.collection_path,
                f"reference/collections/{ref_bundle.collection_id}/collection.json",
                expected_root=ref_bundle.data_root,
            )
        v2_appearance_allowlist = (
            "input.py",
            "shape_cases.json",
            "shape_range.json",
            "metadata.json",
            "roofline.json",
        )
        for name in v2_appearance_allowlist:
            source = ref_bundle.reference_dir / name
            if source.is_symlink():
                raise ValueError(f"Refusing to snapshot symlink: {source}")
            if source.is_file():
                add(source, f"{appearance_dest}/{name}", expected_root=ref_bundle.data_root)
    else:
        reference = ref_bundle.reference_dir
        reference_dest = f"reference/{reference.name}"
        paths["reference_dir"] = reference_dest
        python_dirs.append(reference_dest)
        for source in reference.rglob("*"):
            if source.is_symlink():
                raise ValueError(f"Refusing to snapshot symlink: {source}")
            if source.is_file() and "__pycache__" not in source.parts:
                add(
                    source,
                    f"{reference_dest}/{source.relative_to(reference).as_posix()}",
                    expected_root=reference,
                )
    for role in ("input", "baseline_input"):
        if config.get(role) is None:
            continue
        source = Path(config[role]).resolve()
        root = role
        paths[role] = f"{root}/{source.name}"
        python_dirs.append(root)
        for adjacent in source.parent.iterdir():
            if adjacent.is_file() and adjacent.suffix in _ADJACENT_SUFFIXES:
                add(adjacent, f"{root}/{adjacent.name}")
            elif adjacent.is_dir() and (adjacent / "__init__.py").is_file():
                for item in adjacent.rglob("*"):
                    if item.is_file() and "__pycache__" not in item.parts:
                        add(item, f"{root}/{item.relative_to(source.parent).as_posix()}")
    package = Path(__file__).parent
    for source in package.rglob("*.py"):
        add(source, f"runtime/atrex_bench/{source.relative_to(package).as_posix()}")
    try:
        distribution = importlib.metadata.distribution("atrex-bench")
    except importlib.metadata.PackageNotFoundError:
        distribution = None
    if distribution is not None:
        for item in distribution.files or ():
            if ".dist-info/" in str(item):
                add(Path(distribution.locate_file(item)), f"runtime/{item}")
    return {
        "files": files,
        "paths": paths,
        "python_dirs": python_dirs,
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }


class _ActorRegistry:
    """Driver-owned commits survive GPU worker loss, including lost result replies."""

    def __init__(self, max_retries=3):
        self.handles = {}
        self.max_retries = max_retries
        self.results = {}
        self.attempts = {}
        self.failed_shards = {}

    def _worker_lost(self, execution):
        if execution["status"] != "running":
            return
        end = time.time_ns()
        elapsed = (end - execution["start_utc_ns"]) / 1_000_000_000
        execution.update(
            status="worker_lost", end_utc_ns=end,
            duration_s=elapsed if elapsed >= 0 else None,
            end_time_source="driver_observed_loss", end_time_estimated=True,
        )

    def register(self, handle):
        actor_id = handle._actor_id.hex()
        restarted = actor_id in self.handles
        if restarted:
            for attempts in self.attempts.values():
                if attempts and attempts[-1].get("actor_id") == actor_id:
                    self._worker_lost(attempts[-1])
        self.handles[actor_id] = handle
        return restarted

    def workers(self):
        return list(self.handles.values())

    def begin(self, shard_id, execution):
        if shard_id in self.results:
            return {"cached": self.results[shard_id]}
        if shard_id in self.failed_shards:
            return {"failed": self.failed_shards[shard_id]}
        attempts = self.attempts.setdefault(shard_id, [])
        if attempts:
            if attempts[-1]["status"] == "application_failed":
                raise RuntimeError(f"Cannot retry an application failure: {shard_id}")
            self._worker_lost(attempts[-1])
        if len(attempts) > self.max_retries:
            failed = {
                "shape_ids": list(execution["shape_ids"]),
                "reason": "worker_retry_exhausted",
                "retries": len(attempts) - 1,
                "execution": dict(attempts[-1]),
            }
            self.failed_shards[shard_id] = failed
            return {"failed": failed}
        attempt = len(attempts) + 1
        attempts.append({**execution, "attempt": attempt, "status": "running"})
        return {"attempt": attempt}

    def commit(self, shard_id, result, execution):
        completed = json.loads(execution)
        if (shard_id in self.failed_shards
                or completed["attempt"] != self.attempts[shard_id][-1]["attempt"]
                or (shard_id not in self.results
                    and self.attempts[shard_id][-1]["status"] != "running")):
            raise RuntimeError(f"Stale Ray shard completion: {shard_id}")
        if shard_id in self.results:
            return
        self.results[shard_id] = {"result_json": result, "execution_json": execution}
        self.attempts[shard_id][-1].update(completed, status="completed")

    def fail(self, shard_id, execution, reason):
        failed = json.loads(execution)
        if (shard_id in self.results or shard_id in self.failed_shards
                or failed["attempt"] != self.attempts[shard_id][-1]["attempt"]
                or self.attempts[shard_id][-1]["status"] != "running"):
            raise RuntimeError(f"Stale Ray shard failure: {shard_id}")
        self.attempts[shard_id][-1].update(failed, status="application_failed", reason=reason)

    def progress(self):
        return {
            "completed_shard_ids": sorted(self.results), "attempts": self.attempts,
            "failed_shards": self.failed_shards,
        }


def _runtime_diagnostics(ray, *, actor=False):
    """Record Ray placement and process values without entering a GPU runtime."""
    context = ray.get_runtime_context()
    result = {
        "job_id": str(context.get_job_id()),
        "node_id": str(context.get_node_id()),
        "pid": os.getpid(),
        "assigned_gpu_ids": [str(value) for value in ray.get_gpu_ids()],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "python_executable": sys.executable,
    }
    if actor:
        result["actor_id"] = str(context.get_actor_id())
    return result


def _start_directory_janitor(root, read_fd):
    # Ray force-kills actors, so their Python finalizers cannot remove private
    # sources/checkpoints. The janitor receives only the read end of the actor
    # lifetime pipe and no GPU context. Allow group supervisors to finish first.
    code = """
import os, shutil, sys, time
while os.read(int(sys.argv[1]), 1): pass
time.sleep(float(sys.argv[3]))
shutil.rmtree(sys.argv[2], ignore_errors=True)
"""
    return subprocess.Popen(
        [sys.executable, "-c", code, str(read_fd), str(root), str(_DIRECTORY_CLEANUP_DELAY_S)],
        pass_fds=(read_fd,),
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


class _ShardEvaluator:
    """One GPU per actor; every call still evaluates in fresh subprocesses."""

    def __init__(self, bundle, config, registry):
        import ray

        _check_ray_version(ray)
        self.registry = registry
        restarted = ray.get(registry.register.remote(ray.get_runtime_context().current_actor))
        self.directory = tempfile.TemporaryDirectory(prefix="atrex-bench-ray-")
        self.root = Path(self.directory.name).resolve()
        self.read_fd, self.write_fd = os.pipe()
        self.janitor = _start_directory_janitor(self.root, self.read_fd)
        for name, data in bundle["files"].items():
            if hashlib.sha256(data).hexdigest() != bundle["sha256"][name]:
                raise ValueError("Ray source snapshot hash mismatch")
            target = _safe_bundle_relative_path(self.root, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        python_paths = [
            str(self.root / "runtime"),
            *[str(_safe_bundle_relative_path(self.root, item)) for item in bundle["python_dirs"]],
        ]
        sys.path[:0] = python_paths
        # Replace all PYTHONPATH entries, including image-provided ones: Ray
        # cannot distinguish them from inherited driver-local paths. Native
        # dependencies must be installed in the worker interpreter's site-packages.
        os.environ["PYTHONPATH"] = os.pathsep.join(python_paths)
        self.config = {
            key: value
            for key, value in config.items()
            if key not in _DISTRIBUTION_KEYS
            and key not in {"collection", "operator", "data_dir"}
        }
        self.config.update(
            {
                key: str(_safe_bundle_relative_path(self.root, value))
                for key, value in bundle["paths"].items()
            }
        )
        self.config["distribution"] = "local"
        if restarted:
            # The lost process's lifetime pipe terminates its GPU subprocess group.
            # Do not start another evaluation while that bounded cleanup runs.
            from atrex_bench._process_guard import WORKER_EXIT_GRACE_S

            time.sleep(WORKER_EXIT_GRACE_S)

    def __del__(self):
        for name in ("write_fd", "read_fd"):
            descriptor = getattr(self, name, None)
            if descriptor is not None:
                os.close(descriptor)
                setattr(self, name, None)

    def __call__(self, batch):
        import ray

        from atrex_bench import evaluate, sdk
        from atrex_bench._process_guard import LIFETIME_FD_ENV, supervised_popen

        os.environ[LIFETIME_FD_ENV] = str(self.read_fd)
        original_start = sdk._start_process

        def start(command):
            return supervised_popen(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                bufsize=0,
                start_new_session=True,
            )

        sdk._start_process = start
        try:
            results, executions = [], []
            for shard_id, selected in zip(batch["shard_id"], batch["shape_ids_json"]):
                config = {
                    **self.config,
                    "shape_ids": json.loads(selected),
                    "output": str(self.root / "output" / str(shard_id)),
                }
                execution = {
                    **_runtime_diagnostics(ray, actor=True),
                    "shard_id": str(shard_id),
                    "shape_ids": config["shape_ids"],
                    "start_utc_ns": time.time_ns(),
                }
                admission = ray.get(self.registry.begin.remote(str(shard_id), execution))
                if "cached" in admission:
                    results.append(admission["cached"]["result_json"])
                    executions.append(admission["cached"]["execution_json"])
                    continue
                if "failed" in admission:
                    results.append("")
                    executions.append(json.dumps(admission["failed"]["execution"], allow_nan=False))
                    continue
                execution["attempt"] = admission["attempt"]
                print("[atrex-shard-attempt] " + json.dumps(execution), flush=True)
                started = time.perf_counter_ns()
                try:
                    result = json.dumps(evaluate(config), allow_nan=False)
                except Exception as error:
                    execution.update(
                        end_utc_ns=time.time_ns(),
                        duration_s=(time.perf_counter_ns() - started) / 1_000_000_000,
                        end_time_source="worker", end_time_estimated=False,
                    )
                    try:
                        ray.get(self.registry.fail.remote(
                            str(shard_id), json.dumps(execution, allow_nan=False),
                            f"{type(error).__name__}: {error}"[:1000],
                        ))
                    except Exception as registry_error:
                        print(
                            f"[atrex-ray-registry] {type(registry_error).__name__}: "
                            f"{registry_error}",
                            file=sys.stderr,
                        )
                    raise
                execution.update(
                    end_utc_ns=time.time_ns(),
                    duration_s=(time.perf_counter_ns() - started) / 1_000_000_000,
                    end_time_source="worker", end_time_estimated=False,
                )
                encoded_execution = json.dumps(execution, allow_nan=False)
                # Commit before returning to Data. A replay after object/worker loss
                # reads this value and never invokes an already completed harness.
                ray.get(self.registry.commit.remote(str(shard_id), result, encoded_execution))
                results.append(result)
                executions.append(encoded_execution)
            return {
                "shard_id": batch["shard_id"],
                "result_json": results,
                "execution_json": executions,
            }
        finally:
            sdk._start_process = original_start
            os.environ.pop(LIFETIME_FD_ENV, None)


def _wait_actor_terminated(ray, handle, description):
    # kill is asynchronous. A ready call that wins the race is still allowed
    # to return True; only RayActorError confirms that this handle is dead.
    deadline = time.monotonic() + _ACTOR_TERMINATION_TIMEOUT_S
    message = f"Ray {description} did not terminate"
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(message)
        try:
            ray.get(handle.__ray_ready__.remote(), timeout=remaining)
        except ray.exceptions.RayActorError:
            return
        except ray.exceptions.GetTimeoutError as error:
            raise RuntimeError(message) from error
        time.sleep(min(_ACTOR_TERMINATION_POLL_S, max(0, deadline - time.monotonic())))


def _drain_actors(ray, registry):
    handles = ray.get(registry.workers.remote())
    actor_ids = [handle._actor_id.hex() for handle in handles]
    for handle in handles:
        ray.kill(handle, no_restart=True)
    for handle in handles:
        _wait_actor_terminated(ray, handle, "Data worker")
    return actor_ids


def _terminate_registry(ray, registry):
    ray.kill(registry, no_restart=True)
    _wait_actor_terminated(ray, registry, "worker registry")


def evaluate_ray_data(config):
    """Distribute selected shapes and retain explicit exhausted-shard failures."""
    from atrex_bench import AtrexConfigError, AtrexEvaluationError, merge_evaluation_shards
    from atrex_bench._process_guard import WORKER_EXIT_GRACE_S
    from atrex_bench.shards import select_shape_ids

    validate_distribution(config)
    try:
        import ray
        import ray.data
    except ImportError as error:
        raise AtrexConfigError(
            "ray_data requires ray[data]>=2.54,<2.57 on driver and workers"
        ) from error
    try:
        _check_ray_version(ray)
    except ValueError as error:
        raise AtrexConfigError(str(error)) from error
    from atrex_bench.dataset.resolver import resolve_reference_bundle

    try:
        ref_bundle = resolve_reference_bundle(
            reference_dir=Path(config["reference_dir"]) if config.get("reference_dir") else None,
            data_dir=Path(config["data_dir"]) if config.get("data_dir") else None,
            collection=config.get("collection"),
            operator=config.get("operator"),
            require_files=True,
        )
        all_ids = sorted(json.loads(ref_bundle.shapes_path.read_text(encoding="utf-8")))
        all_ids = select_shape_ids(all_ids, all_ids)
        selected_ids = select_shape_ids(all_ids, config.get("shape_ids"))
    except (OSError, ValueError, TypeError) as error:
        raise AtrexConfigError(f"Invalid Ray shape set: {error}") from error
    size = config.get("ray_shapes_per_shard", 1)
    shards = [selected_ids[index : index + size] for index in range(0, len(selected_ids), size)]
    if not shards:
        raise AtrexConfigError("ray_data requires at least one shape")
    maximum = min(config.get("ray_max_workers", len(shards)), len(shards))
    max_retries = config.get("ray_max_shard_retries", 3)
    # Actor recovery RPCs can fail before admission; only the registry counts harness attempts.
    transport_retries = 2 * (max_retries + 1)
    namespace = (
        os.environ.get("AGATE_RAY_NAMESPACE")
        or config.get("ray_namespace")
        or f"atrex-bench-{uuid.uuid4().hex}"
    )
    resources = config.get("ray_resources", {})
    placement = {"resources": resources}
    if config.get("ray_node_selector"):
        placement["label_selector"] = config["ray_node_selector"]
    registry = None
    actor_ids = []
    data_context = None
    retry_context = {}
    register_by_value = False
    failure = None
    try:
        try:
            ray.init(address="auto", namespace=namespace, log_to_driver=False)
            data_context = ray.data.DataContext.get_current()
            retry_context = {
                key: getattr(data_context, key)
                for key in (
                    "actor_task_retry_on_errors", "retried_map_errors", "max_errored_blocks"
                )
                if hasattr(data_context, key)  # retried_map_errors was added in Ray 2.56.
            }
            # Never retry user exceptions or silently drop failed shards under
            # an inherited DataContext setting.
            data_context.actor_task_retry_on_errors = False
            if "retried_map_errors" in retry_context:
                data_context.retried_map_errors = False
            data_context.max_errored_blocks = 0
            # The wheel may exist only on the driver. Ship the small adapter by
            # value; actors materialize the Python snapshot before importing SDK.
            register_by_value = __name__ not in ray.cloudpickle.list_registry_pickle_by_value()
            if register_by_value:
                ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])
        except Exception as error:
            raise AtrexConfigError(f"Ray initialization failed: {error}") from error
        driver = _runtime_diagnostics(ray)
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        registry = ray.remote(num_cpus=0, max_restarts=0)(_ActorRegistry).options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(driver["node_id"], soft=False),
        ).remote(max_retries)
        bundle = _snapshot_sources(config)
        rows = [
            {"shard_id": f"shape-{index:06d}", "shape_ids_json": json.dumps(ids)}
            for index, ids in enumerate(shards)
        ]
        dataset = ray.data.from_items(rows, override_num_blocks=len(rows)).map_batches(
            _ShardEvaluator,
            batch_size=1,
            num_gpus=1,
            compute=ray.data.ActorPoolStrategy(
                min_size=maximum, max_size=maximum, max_tasks_in_flight_per_actor=1
            ),
            fn_constructor_args=(bundle, config, registry),
            max_restarts=len(shards) * transport_retries,
            max_task_retries=transport_retries,
            **placement,
        )
        results = dataset.take_all()
        if {row["shard_id"] for row in results} != {row["shard_id"] for row in rows}:
            raise AtrexEvaluationError("Missing or unknown Ray shard results")
        if len(results) != len(rows):
            raise AtrexEvaluationError("Duplicate Ray shard results")
        results.sort(key=lambda row: row["shard_id"])
        progress = ray.get(registry.progress.remote())
        successful = [row for row in results if row["result_json"]]
        failed_shards = progress["failed_shards"]
        if ({row["shard_id"] for row in results if not row["result_json"]} != set(failed_shards)
                or {row["shard_id"] for row in successful} != set(progress["completed_shard_ids"])):
            raise AtrexEvaluationError("Ray shard results differ from committed terminal evidence")
        if not successful:
            raise AtrexEvaluationError("All Ray evaluation shards failed")
        failed_shapes = [
            {"shape_id": shape_id, "reason": failed_shards[row["shard_id"]]["reason"],
             "retries": failed_shards[row["shard_id"]]["retries"]}
            for row in rows if row["shard_id"] in failed_shards
            for shape_id in json.loads(row["shape_ids_json"])
        ]
        merged = merge_evaluation_shards(
            [json.loads(row["result_json"]) for row in successful],
            shape_ids=selected_ids, failed_shapes=failed_shapes,
        )
        executions = [json.loads(row["execution_json"]) for row in results]
    except BaseException as error:
        failure = error
        raise
    finally:
        try:
            try:
                if registry is not None:
                    actor_ids = _drain_actors(ray, registry)
            finally:
                try:
                    if registry is not None:
                        _terminate_registry(ray, registry)
                finally:
                    try:
                        if (register_by_value
                                and __name__ in ray.cloudpickle.list_registry_pickle_by_value()):
                            ray.cloudpickle.unregister_pickle_by_value(sys.modules[__name__])
                    finally:
                        try:
                            for key, value in retry_context.items():
                                setattr(data_context, key, value)
                        finally:
                            ray.shutdown()
        except Exception as cleanup_error:
            if failure is None:
                raise
            # Preserve the primary failure, including on Python 3.10, while
            # keeping a failed cleanup visible in the captured driver stderr.
            print(f"[atrex-ray-cleanup] {type(cleanup_error).__name__}: {cleanup_error}",
                  file=sys.stderr)
    merged["distribution"] = {
        "schema_version": RAY_DATA_DISTRIBUTION_SCHEMA_VERSION,
        "mode": "ray_data",
        "max_workers": maximum,
        "shard_count": len(shards),
        "worker_num_gpus": 1,
        "worker_exit_grace_s": WORKER_EXIT_GRACE_S,
        "namespace": namespace,
        "driver_job_id": driver["job_id"],
        "driver": driver,
        "shards": executions,
        "worker_actor_ids": actor_ids,
        "max_shard_retries": max_retries,
        "shard_attempts": progress["attempts"],
        "ray_version": ray.__version__,
        "source_snapshot_sha256": hashlib.sha256(
            json.dumps(bundle["sha256"], sort_keys=True).encode()
        ).hexdigest(),
    }
    return merged
