# ruff: noqa: T201
"""Read current HF status and development artifacts without submitting jobs."""

import json
from pathlib import Path

from huggingface_hub import BucketFile, HfApi, HfFileSystem

ROOT = Path(__file__).resolve().parent
receipt = json.loads((ROOT / "hf-screen-v1-job.json").read_bytes())
api = HfApi()
job = api.inspect_job(job_id=receipt["id"], namespace="simrendo")
print(json.dumps({"status": job.status.stage, "message": job.status.message}), flush=True)
lines = []
try:
    for line in api.fetch_job_logs(job_id=job.id, namespace="simrendo", tail=25):
        lines.append(line)
except Exception as error:
    print(f"Log fetch: {type(error).__name__}", flush=True)
(ROOT / "hf-screen-v1-latest.log").write_text("\n".join(lines))
print("\n".join(lines)[-7000:], flush=True)
fs = HfFileSystem()
base = f"buckets/simrendo/halo-claims-checkpoints/{receipt['run_id']}"
files = {
    entry.path
    for entry in api.list_bucket_tree("simrendo/halo-claims-checkpoints", prefix=receipt["run_id"], recursive=True)
    if isinstance(entry, BucketFile)
}
for variant in ("base", "checkpoint-45", "checkpoint-90", "checkpoint-120"):
    server_log = f"{receipt['run_id']}/{variant}/vllm.log"
    if server_log in files:
        log = fs.read_bytes("buckets/simrendo/halo-claims-checkpoints/" + server_log).decode()
        print(json.dumps({"variant": variant, "vllm_tail": log.splitlines()[-5:]}), flush=True)
    for domain in ("refunds", "access"):
        journal = f"{receipt['run_id']}/{variant}/{domain}/completed-episodes-journal.jsonl"
        if journal in files:
            rows = [
                json.loads(line)
                for line in fs.read_bytes("buckets/simrendo/halo-claims-checkpoints/" + journal).splitlines()
                if line.strip()
            ]
            print(
                json.dumps(
                    {
                        "variant": variant,
                        "domain": domain,
                        "completed_journal_episodes": len(rows),
                        "api_failures": sum(bool(row.get("error")) for row in rows),
                    }
                ),
                flush=True,
            )
        if f"{receipt['run_id']}/{variant}/{domain}/eval.log" not in files:
            continue
        prefix = f"{base}/{variant}/{domain}"
        try:
            log = fs.read_bytes(prefix + "/eval.log").decode()
            output = log.splitlines()
            progress = [line for line in output if " done" in line]
            print(
                json.dumps({"variant": variant, "domain": domain, "progress": progress[-1:] or output[-2:]}),
                flush=True,
            )
        except FileNotFoundError:
            continue
