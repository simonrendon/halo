"""Seed-17 Ops Claims runtime shared by private compute launchers."""

import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path


ROOT = Path("/pilot")
REPO = ROOT / "repo"
RESULTS = Path("/pilot-results")
HF = Path(os.environ.get("HALO_CLAIMS_HF_HOME", "/halo-hf-cache"))
MODEL = "unsloth/gpt-oss-20b-BF16"
REVISION = "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
VLLM_PY = "/opt/claims-rollout/bin/python"
VLLM_SITE = "/opt/claims-rollout/lib/python3.12/site-packages"
VLLM_OPT = Path("/opt")
REQUESTER = "anthropic/claude-haiku-5.5"
REQUESTER_URL = "https://openrouter.ai/api/v1"
TRAIN_TIMEOUT = 2700
REGISTERED_TIMEOUT = 4 * 60 * 60
EVAL_TIMEOUT = 720


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def runtime_env(*, rollout=False):
    env = {
        **os.environ,
        "HF_HOME": str(HF),
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "NO_PROXY": "127.0.0.1,localhost",
        "NCCL_IB_DISABLE": "1",
        "NCCL_NET": "Socket",
        "NCCL_P2P_LEVEL": "NVL",
        "NCCL_SOCKET_IFNAME": "=lo",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if rollout:
        env.update(
            PYTHONPATH=f"{VLLM_OPT / 'vllm_patches'}:{VLLM_OPT / 'nccl_compat'}",
            PYTHONSAFEPATH="1",
            VLLM_NCCL_SO_PATH=f"{VLLM_SITE}/nvidia/nccl/lib/libnccl.so.2",
            VLLM_USE_V2_MODEL_RUNNER="1",
            VLLM_ENFORCE_STRICT_TOOL_CALLING="0",
            VLLM_NO_USAGE_STATS="1",
        )
        env.pop("OPENROUTER_API_KEY", None)
    else:
        env.update(
            PYTHONPATH=str(REPO),
            DIST_NCCL_TIMEOUT_MINUTES="60",
            RAY_TMPDIR="/tmp/ops-claims-ray",
            HALO_DATA_ROOT="/tmp/ops-claims-scratch",
            TMPDIR="/tmp",
        )
    return env


def verify_inputs():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    for base, key in ((ROOT, "input_sha256"), (REPO, "source_files")):
        for name, digest in manifest[key].items():
            if hashlib.sha256((base / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Input digest mismatch for {name}")
    return manifest


def hardware_preflight(expected_gpus):
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader"],
        text=True,
    )
    rows = devices.strip().splitlines()
    if len(rows) != expected_gpus or any(
        int(row.split(",")[1].split()[0]) < 68000 for row in rows
    ):
        raise RuntimeError(
            f"The pilot needs {expected_gpus} free Hopper GPUs, found {devices}"
        )
    print(devices, flush=True)
    topo = subprocess.run(["nvidia-smi", "topo", "-m"], check=False)
    if topo.returncode and expected_gpus > 1:
        print(
            "NVML topology unavailable. Checking peer communication with an NCCL all-reduce.",
            flush=True,
        )
        subprocess.run(
            [
                "torchrun",
                "--standalone",
                f"--nproc-per-node={expected_gpus}",
                "--no-python",
                sys.executable,
                "-c",
                """
import os
from datetime import timedelta
import torch
import torch.distributed as dist

rank = int(os.environ['LOCAL_RANK'])
device = torch.device('cuda', rank)
torch.cuda.set_device(device)
assert torch.cuda.get_device_capability(device) == (9, 0)
dist.init_process_group('nccl', device_id=device, timeout=timedelta(seconds=60))
value = torch.tensor(rank + 1, device=device)
dist.all_reduce(value)
world = dist.get_world_size()
assert value.item() == world * (world + 1) // 2
dist.destroy_process_group()
""",
            ],
            cwd=REPO,
            env=runtime_env(),
            check=True,
            timeout=100,
        )
    subprocess.run(["free", "-h"], check=True)
    subprocess.run(["df", "-h", "/tmp", "/dev/shm", str(RESULTS), str(HF)], check=True)
    if shutil.disk_usage("/tmp").free < 50 * 1024**3:
        raise RuntimeError("Pilot scratch has less than 50 GiB free")
    snapshot = HF / f"hub/models--unsloth--gpt-oss-20b-BF16/snapshots/{REVISION}"
    if not any(snapshot.glob("*.safetensors")):
        raise FileNotFoundError(f"Model shards missing from {snapshot}")
    return snapshot


@contextmanager
def managed_process(command, env, path):
    with path.open("wb") as stream:
        child = subprocess.Popen(
            command,
            env=env,
            cwd=REPO,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            yield child
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=10)


def serving_args(model, port, tp, *, training):
    flags = [
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(tp),
        "--gpu-memory-utilization",
        "0.88",
        "--safetensors-load-strategy",
        "prefetch",
        "--max-model-len",
        "49152",
        "--max-cudagraph-capture-size",
        "16",
        "--dtype",
        "auto",
        "--moe-backend",
        "triton",
        "--enable-prefix-caching",
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--enable-auto-tool-choice",
        "--tool-parser-plugin",
        str(VLLM_OPT / "gpt_oss_text_tool_parser.py"),
        "--tool-call-parser",
        "gpt_oss_text",
        "--reasoning-parser-plugin",
        str(VLLM_OPT / "gpt_oss_reasoning_parser.py"),
        "--reasoning-parser",
        "openai_gptoss",
        "--chat-template",
        str(REPO / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"),
        "--served-model-name",
        MODEL,
    ]
    if training:
        flags += [
            "--revision",
            REVISION,
            "--enable-return-routed-experts",
            "--weight-transfer-config",
            '{"backend":"nccl"}',
        ]
    return flags


def rollout_command(args):
    return [VLLM_PY, "-m", "vllm.entrypoints.cli.main", "serve", *args]


def wait_for_servers(servers, timeout=360):
    pending = dict(servers)
    deadline = time.monotonic() + timeout
    while pending:
        for port, process in list(pending.items()):
            if process.poll() is not None:
                raise RuntimeError(
                    f"vLLM on {port} exited with code {process.returncode}"
                )
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/v1/models", timeout=3
                ) as response:
                    names = {row["id"] for row in json.load(response)["data"]}
                if MODEL not in names:
                    raise RuntimeError(f"vLLM on {port} failed to advertise {MODEL}")
                del pending[port]
            except OSError:
                pass
        if pending and time.monotonic() >= deadline:
            raise TimeoutError(f"vLLM startup exceeded {timeout}s on {list(pending)}")
        if pending:
            time.sleep(3)


def verify_rollout_replicas(ports):
    payload = json.dumps(
        {
            "model": MODEL,
            "prompt": "The support ticket was reviewed and the decision was",
            "temperature": 0,
            "max_tokens": 1,
            "logprobs": 1,
        }
    ).encode()
    observations = []
    for port in ports:
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            choice = json.load(response)["choices"][0]["logprobs"]
        observations.append((choice["tokens"][0], choice["token_logprobs"][0]))
    tokens, logprobs = zip(*observations)
    if len(set(tokens)) != 1 or any(not math.isfinite(value) for value in logprobs):
        raise RuntimeError(
            "TP=1 rollout replicas disagree on the fixed base-model probe"
        )
    spread = max(logprobs) - min(logprobs)
    if spread > 0.05:
        raise RuntimeError(f"TP=1 rollout base-model probe spread is {spread:.4f} nats")
    return {"replicas": len(observations), "probe_logprob_spread_nats": spread}


def run_training_command(command, out, timeout, *, publisher=None, gate_deadline=None):
    with managed_process(
        command,
        {**runtime_env(), "CUDA_VISIBLE_DEVICES": "0,1,2,3"},
        out / "trainer.log",
    ) as child:
        deadline = time.monotonic() + timeout
        with (out / "trainer.log").open() as read:
            while child.poll() is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError("The trainer reached the configured time limit")
                if publisher is not None:
                    publisher.submit_completed()
                    if (
                        time.monotonic() >= gate_deadline
                        and not (publisher.scratch / "timing-gate.json").is_file()
                    ):
                        raise TimeoutError(
                            "The first 30 steps missed the timing-check deadline"
                        )
                print(read.read(), end="", flush=True)
                time.sleep(4)
            print(read.read(), end="", flush=True)
        if child.returncode:
            raise RuntimeError(f"Trainer exited with code {child.returncode}")


def manifest_weights(directory):
    weights = sorted(directory.glob("*.safetensors"))
    if not weights or not (directory / "config.json").is_file():
        raise ValueError(f"Missing merged Hugging Face weights in {directory}")
    payload = {path.name: path.stat().st_size for path in weights}
    return payload


def report_token_accounting(out, config):
    counts = Counter()
    steps = set(range(1, config["max_steps"] + 1))
    for rank in range(4):
        path = out / "checkpoints" / "token-accounting" / f"rank-{rank}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if Counter(row["step"] for row in rows) != dict.fromkeys(
            steps, config["gradient_accumulation_steps"]
        ):
            raise ValueError(f"Unexpected GRPO loss-call accounting on rank {rank}")
        for row in rows:
            counts[row["step"]] += row["loss_mask_tokens"]
    return {
        "loss_mask_tokens_by_step": dict(sorted(counts.items())),
        "loss_mask_tokens_total": sum(counts.values()),
    }


def preflight():
    manifest = verify_inputs()
    for python, rollout in ((sys.executable, False), (VLLM_PY, True)):
        subprocess.run(
            [
                python,
                "-c",
                "from importlib.metadata import version; assert version('nvidia-nccl-cu13') == '2.31.2'",
            ],
            env=runtime_env(rollout=rollout),
            check=True,
        )
    subprocess.run(
        [
            VLLM_PY,
            "-c",
            f"import halo; assert halo.__file__.startswith({str(VLLM_OPT / 'nccl_compat') + '/'!r})",
        ],
        cwd=REPO,
        env=runtime_env(rollout=True),
        check=True,
    )
    subprocess.run(
        [
            VLLM_PY,
            "-c",
            "from importlib.metadata import version; print('vLLM', version('vllm'))",
        ],
        env=runtime_env(rollout=True),
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json
from pathlib import Path
from datasets import load_from_disk
from halo.entrypoints.eval_contract import load_training_contract
from halo.trainers.grpo.environmental.environmental_rules import reject_straddling_train_groups

root = Path('/pilot')
data = load_from_disk(str(root / 'refunds/hf'))
canonical = [json.loads(line) for line in (root / 'refunds/train.jsonl').read_text().splitlines()]
assert len(canonical) == 4000 and data['train'].to_list() == canonical
contract = load_training_contract(str(root / 'outcome.yaml'))
assert contract.env_config.to_env_config()['prompt'] == 'guided'
args = json.loads((root / 'outcome.yaml').read_text())
assert type(args['learning_rate']) is float and args['learning_rate'] > 0
reject_straddling_train_groups(
    args['per_device_train_batch_size'],
    args.get('steps_per_generation', args['gradient_accumulation_steps']),
    args['num_generations'],
)
""",
        ],
        cwd=REPO,
        env=runtime_env(),
        check=True,
        timeout=180,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/cpu/environments/test_ops_claims_baselines.py",
            "tests/cpu/environments/test_ops_claims_sft.py",
        ],
        cwd=REPO,
        env=runtime_env(),
        check=True,
        timeout=600,
    )
    return manifest["source_sha256"]


def gpu_preflight():
    hardware_preflight(1)
    log = Path("/tmp/pilot-vllm-probe.log")
    args = serving_args(MODEL, 8000, 1, training=True)
    env = {**runtime_env(rollout=True), "VLLM_SERVER_DEV_MODE": "1"}
    try:
        with managed_process(rollout_command(args), env, log) as process:
            wait_for_servers([(8000, process)], timeout=300)
            url = "http://127.0.0.1:8000/server_info?config_format=json"
            with urllib.request.urlopen(url, timeout=10) as reply:
                assert "vllm_config" in json.load(reply)
    except Exception:
        with log.open("rb") as handle:
            handle.seek(max(0, log.stat().st_size - 7000))
            print(handle.read().decode(errors="replace"), flush=True)
        raise


def train(run_id, timeout=TRAIN_TIMEOUT, *, publisher=None, rollout_tp=2):
    from ruamel.yaml import YAML

    out = RESULTS / run_id
    out.mkdir(mode=0o700)
    config = YAML(typ="safe")
    args = config.load((ROOT / "outcome.yaml").read_text())
    working = publisher.scratch if publisher is not None else out
    args["output_dir"] = str(working / "checkpoints")
    if os.environ.get("HALO_CLAIMS_RAY_ADDRESS"):
        args["ray_address"] = os.environ["HALO_CLAIMS_RAY_ADDRESS"]
        print(f"Using shared Ray cluster at {args['ray_address']}", flush=True)
    rollout_layout = [
        (8000 + index, ",".join(str(gpu) for gpu in range(start, start + rollout_tp)))
        for index, start in enumerate(range(4, 8, rollout_tp))
    ]
    if rollout_tp == 1:
        args["rollout_sync_topology"] = "per_server"
        args["rollout_server_configs"] = [
            {"url": f"http://localhost:{port}", "group_port": 51216 + index}
            for index, (port, _) in enumerate(rollout_layout)
        ]
    with (out / "train.yaml").open("w") as handle:
        config.dump(args, handle)
    shutil.copyfile(ROOT / "manifest.json", out / "input-manifest.json")
    started = time.monotonic()
    try:
        hardware_preflight(8)
        with ExitStack() as processes:
            servers = []
            for port, gpus in rollout_layout:
                flags = serving_args(MODEL, port, rollout_tp, training=True)
                env = {
                    **runtime_env(rollout=True),
                    "CUDA_VISIBLE_DEVICES": gpus,
                    "VLLM_SERVER_DEV_MODE": "1",
                }
                proc = processes.enter_context(
                    managed_process(
                        rollout_command(flags), env, out / f"vllm-{port}.log"
                    )
                )
                servers.append((port, proc))
            wait_for_servers(servers)
            if rollout_tp == 1:
                write_json(
                    out / "replica-preflight.json",
                    verify_rollout_replicas(port for port, _ in servers),
                )
            command = [
                "torchrun",
                "--standalone",
                "--nproc_per_node=4",
                str(ROOT / "account_grpo_tokens.py")
                if (ROOT / "account_grpo_tokens.py").is_file()
                else "scripts/training/grpo/environmental.py",
                str(out / "train.yaml"),
            ]
            gate_deadline = None
            if publisher is not None:
                from registered_timing import GATE_LIMIT_SECONDS

                gate_deadline = (
                    float(os.environ["HALO_CLAIMS_GATE_START"]) + GATE_LIMIT_SECONDS
                )
            run_training_command(
                command,
                out,
                max(1, timeout - (time.monotonic() - started) - 180),
                publisher=publisher,
                gate_deadline=gate_deadline,
            )
        gate = None
        final_step = args["max_steps"]
        if publisher is not None:
            from registered_timing import GATE_STEP

            publisher.finish()
            gate = json.loads((working / "timing-gate.json").read_bytes())
            write_json(out / "timing-gate.json", gate)
            if not gate["continue_training"]:
                final_step = GATE_STEP
        checkpoint = working / "checkpoints" / f"checkpoint-{final_step}"
        weights = manifest_weights(checkpoint)
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        if state["global_step"] != final_step:
            raise ValueError(
                "The merged checkpoint does not correspond to the configured final step"
            )
        summary = {
            "checkpoint": str(out / "checkpoints" / checkpoint.name),
            "files": weights,
            "global_step": state["global_step"],
            "log_history": state["log_history"],
        }
        if (ROOT / "account_grpo_tokens.py").is_file():
            summary["token_accounting"] = report_token_accounting(
                working, {**args, "max_steps": final_step}
            )
        if gate is not None:
            summary["timing_gate"] = gate
            receipts = {path.name: path for path in working.glob("published-*.json")}
            for name, path in receipts.items():
                shutil.copyfile(path, out / name)
            shutil.copytree(
                working / "checkpoints/token-accounting", out / "token-accounting"
            )
        write_json(out / "training-summary.json", summary)
        return summary
    except Exception as error:
        write_json(out / "training-error.json", {"error": str(error)})
        for path in sorted(out.glob("*.log")):
            with path.open("rb") as handle:
                handle.seek(max(0, path.stat().st_size - 7000))
                print(
                    f"\n{path.name}\n{handle.read().decode(errors='replace')}",
                    flush=True,
                )
        raise


def weights_fingerprint(checkpoint):
    content = {}
    for name in manifest_weights(checkpoint):
        with (checkpoint / name).open("rb") as handle:
            content[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def reload_and_evaluate(run_id):
    out = RESULTS / run_id
    config = json.loads((ROOT / "outcome.yaml").read_text())
    checkpoint = out / "checkpoints" / f"checkpoint-{config['max_steps']}"
    state = json.loads((checkpoint / "trainer_state.json").read_bytes())
    if state["global_step"] != config["max_steps"]:
        raise ValueError("Reload requires the verified final checkpoint")
    environment = config["environment_kwargs"]
    decision_mode = environment.get("decision_mode", "agent")
    hardware_preflight(1)
    flags = serving_args(str(checkpoint), 8000, 1, training=False)
    env = {**runtime_env(rollout=True), "VLLM_SERVER_DEV_MODE": "0"}
    with managed_process(
        rollout_command(flags), env, out / "reload-vllm.log"
    ) as process:
        fingerprint = weights_fingerprint(checkpoint)
        serving = {
            "runtime": "pinned Halo vLLM 0.32.0",
            "flags": flags,
            "dev_mode": False,
            "checkpoint_sha256": fingerprint,
            "template_sha256": hashlib.sha256(
                (REPO / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read_bytes()
            ).hexdigest(),
        }
        serving_id = hashlib.sha256(
            json.dumps(serving, sort_keys=True).encode()
        ).hexdigest()
        write_json(out / "reload-serving.json", serving)
        wait_for_servers([(8000, process)], timeout=300)
        summaries = {}
        for domain in ("refunds", "access"):
            destination = out / "evaluation" / domain
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.environments.inference.eval_ops_arena",
                    "--environment",
                    "ops_claims",
                    "--domain",
                    domain,
                    "--data",
                    str(ROOT / f"{domain}-pilot-dev.jsonl"),
                    "--prompt",
                    environment["prompt"],
                    "--decision-mode",
                    decision_mode,
                    "--model",
                    MODEL,
                    "--checkpoint-id",
                    f"sha256:{fingerprint}",
                    "--serving-config-id",
                    f"sha256:{serving_id}",
                    "--base-url",
                    "http://127.0.0.1:8000/v1",
                    "--temperature",
                    "1.0",
                    "--max-tokens",
                    "4096",
                    "--extra-body",
                    '{"reasoning_effort":"low"}',
                    "--max-turns",
                    "20",
                    "--concurrency",
                    "8",
                    "--customer-backend",
                    "llm",
                    "--customer-model",
                    REQUESTER,
                    "--customer-base-url",
                    REQUESTER_URL,
                    "--out",
                    str(destination),
                ],
                cwd=REPO,
                env=runtime_env(),
                check=True,
                timeout=240,
            )
            summaries[domain] = json.loads((destination / "summary.json").read_text())[
                "overall"
            ]
        write_json(out / "evaluation-summary.json", summaries)
        return summaries
