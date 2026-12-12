# ruff: noqa: PLC0415, T201
"""Own one CPU-only Ray cluster and check its full actor budget before model staging."""

import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

WORK = Path("/tmp/halo-ray-bootstrap")
RAY_ROOT = Path("/tmp/halo-ray")
RAY_LIMITS = {
    "RAY_worker_num_grpc_internal_threads": "1",
    "RAY_num_grpc_internal_threads": "1",
    "RAY_num_server_call_thread": "2",
    "RAY_core_worker_num_server_call_thread": "1",
    "RAY_gcs_server_rpc_server_thread_num": "2",
    "RAY_gcs_server_rpc_client_thread_num": "2",
    "RAY_object_manager_rpc_threads_num": "1",
    "RAY_worker_maximum_startup_concurrency": "8",
    "RAY_enable_worker_prestart": "0",
    "RAY_prestart_worker_first_driver": "0",
    "OMP_NUM_THREADS": "1",
    "OMP_THREAD_LIMIT": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTORCH_NVML_BASED_CUDA_CHECK": "1",
}


def limits():
    import resource

    result = {
        "cpu_count": os.cpu_count(),
        "cpu_affinity_count": len(os.sched_getaffinity(0)),
        "rlimit_nproc": resource.getrlimit(resource.RLIMIT_NPROC),
        "rlimit_stack": resource.getrlimit(resource.RLIMIT_STACK),
    }
    for name in ("pids.max", "pids.current", "pids.peak", "pids.events", "cpu.max", "memory.max"):
        path = Path("/sys/fs/cgroup") / name
        if path.exists():
            result[name] = path.read_text().strip()
    return result


async def construct_production_actors(rank, count=32):
    import asyncio

    from halo.environments.rollouts.ray_actors import EnvironmentActor, _RemoteEnginePauseClock

    config = json.loads(Path("/pilot/outcome.yaml").read_text())
    clock = _RemoteEnginePauseClock.remote()
    actors = [
        EnvironmentActor.remote(index, config["environment_type"], config["environment_kwargs"], clock)
        for index in range(count)
    ]
    await asyncio.wait_for(asyncio.gather(*[actor.shutdown.remote() for actor in actors]), timeout=240)
    return actors, clock


def measure_production_workers(expected):
    import psutil

    workers = []
    for process in psutil.process_iter(["pid", "cmdline", "num_threads"]):
        try:
            if any("ray::EnvironmentActor" in argument for argument in (process.info["cmdline"] or [])):
                workers.append({"pid": process.pid, "threads": process.info["num_threads"]})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if len(workers) != expected:
        raise RuntimeError(f"Expected {expected} live production actor processes, found {len(workers)}")
    return workers


def probe(address, rank):
    import asyncio

    import ray

    ray.init(address=address, ignore_reinit_error=True, include_dashboard=False)

    async def run():
        actors, clock = await construct_production_actors(rank)
        (WORK / f"probe-{rank}.json").write_text(json.dumps({"actors": len(actors)}))
        print(f"Ray rank {rank}: 32 production actors and pause clock responded", flush=True)
        deadline = time.monotonic() + 240
        while not (WORK / "release-probes").exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("The production actor probes did not rendezvous")
            await asyncio.sleep(1)

    try:
        asyncio.run(run())
    finally:
        ray.shutdown()


def cpu_check():
    import asyncio
    import faulthandler

    faulthandler.enable()
    faulthandler.dump_traceback_later(60, repeat=True)
    os.environ.update(RAY_LIMITS)
    import ray

    ray.init(
        include_dashboard=False,
        num_cpus=8,
        num_gpus=0,
        object_store_memory=1024**3,
        _temp_dir="/tmp/halo-ray-cpu-check",
    )

    async def run():
        pools = await asyncio.gather(*[construct_production_actors(rank, 2) for rank in range(4)])
        workers = measure_production_workers(8)
        print(
            json.dumps(
                {
                    "cpu_check_passed": True,
                    "production_actors": len(workers),
                    "pause_clocks": len(pools),
                    "worker_threads_max": max(w["threads"] for w in workers),
                }
            ),
            flush=True,
        )

    try:
        asyncio.run(run())
        print("Actor loop closed; shutting down CPU Ray instance", flush=True)
    finally:
        ray.shutdown()
        faulthandler.cancel_dump_traceback_later()
        print("CPU Ray cleanup complete", flush=True)


def head():
    import ray

    context = ray.init(
        include_dashboard=False, num_cpus=128, num_gpus=0, object_store_memory=32 * 1024**3, _temp_dir=str(RAY_ROOT)
    )
    ready = WORK / "ready.tmp"
    ready.write_text(
        json.dumps(
            {
                "address": context.address_info["gcs_address"],
                "ray_version": ray.__version__,
                "resources": ray.cluster_resources(),
            }
        )
    )
    ready.replace(WORK / "ready.json")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        while True:
            time.sleep(1)
    finally:
        ray.shutdown()


def capture_logs(out):
    out.mkdir(exist_ok=True)
    for path in RAY_ROOT.glob("session_*/logs/*"):
        if path.parent.parent.is_symlink():
            continue
        if (
            path.name
            in (
                "raylet.err",
                "raylet.out",
                "gcs_server.err",
                "gcs_server.out",
                "dashboard_agent.log",
                "runtime_env_agent.log",
            )
            or path.name.startswith("python-core-driver-")
        ) and path.is_file():
            with path.open("rb") as source:
                source.seek(max(0, path.stat().st_size - 1024**2))
                (out / f"{path.parent.parent.name}-{path.name}").write_bytes(source.read())


@contextmanager
def shared_ray(runtime, run_id):
    started = time.monotonic()
    WORK.mkdir()
    out = runtime.RESULTS / f"{run_id}-bootstrap"
    out.mkdir()
    os.environ.update(RAY_LIMITS)
    initial_limits = limits()
    (out / "initial-limits.json").write_text(json.dumps(initial_limits, indent=2) + "\n")
    print(f"Ray bootstrap limits: {json.dumps(initial_limits)}", flush=True)
    env = {**runtime.runtime_env(), "CUDA_VISIBLE_DEVICES": ""}
    try:
        with runtime.managed_process([sys.executable, __file__, "head"], env, out / "ray-head.log") as service:
            deadline = time.monotonic() + 120
            while not (WORK / "ready.json").is_file():
                if service.poll() is not None:
                    raise RuntimeError(f"Shared Ray head exited with status {service.returncode}")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Shared Ray head did not become ready in 120 seconds")
                time.sleep(1)
            info = json.loads((WORK / "ready.json").read_text())
            address = info["address"]
            print(f"Shared Ray head ready: {json.dumps(info)}", flush=True)
            clients = []
            files = []
            try:
                for rank in range(4):
                    file = (out / f"probe-rank-{rank}.log").open("wb")
                    files.append(file)
                    clients.append(
                        subprocess.Popen(
                            [sys.executable, __file__, "probe", address, str(rank)],
                            env=env,
                            stdout=file,
                            stderr=subprocess.STDOUT,
                        )
                    )
                deadline = time.monotonic() + 300
                measured_workers = None
                while any(client.poll() is None for client in clients):
                    if measured_workers is None and len(list(WORK.glob("probe-*.json"))) == 4:
                        measured_workers = measure_production_workers(128)
                        (out / "production-workers.json").write_text(json.dumps(measured_workers, indent=2) + "\n")
                        (WORK / "release-probes").touch()
                    if service.poll() is not None or any(client.poll() not in (None, 0) for client in clients):
                        raise RuntimeError("Shared Ray client or head failed during the 128-actor probe")
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Shared Ray production-actor probe exceeded 300 seconds")
                    time.sleep(1)
                if any(client.returncode != 0 for client in clients):
                    raise RuntimeError("Shared Ray client registration failed")
            finally:
                for client in clients:
                    if client.poll() is None:
                        client.kill()
                    client.wait()
                for file in files:
                    file.close()
            worker_threads = [worker["threads"] for worker in measured_workers]
            info.update(
                probe_clients=4,
                probe_actors=128,
                production_pause_clocks=4,
                bootstrap_seconds=time.monotonic() - started,
                worker_threads_max=max(worker_threads),
                resource_limits=limits(),
                ray_limits=RAY_LIMITS,
            )
            (out / "ready.json").write_text(json.dumps(info, indent=2) + "\n")
            print(
                f"Shared Ray production preflight passed: 4 clients, 128 actors, 4 pause clocks, {info['bootstrap_seconds']:.1f}s",
                flush=True,
            )
            yield address
    finally:
        (out / "final-limits.json").write_text(json.dumps(limits(), indent=2) + "\n")
        capture_logs(out)
        for path in sorted(out.glob("*.log")):
            with path.open("rb") as source:
                source.seek(max(0, path.stat().st_size - 3000))
                print(f"{path.name}\n{source.read().decode(errors='replace')}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "head":
        head()
    elif sys.argv[1] == "cpu-check":
        cpu_check()
    else:
        probe(sys.argv[2], int(sys.argv[3]))
