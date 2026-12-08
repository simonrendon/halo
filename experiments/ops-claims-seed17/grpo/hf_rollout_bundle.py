"""Stage the pinned public vLLM image files without a paid Docker Space."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import venv
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import BucketFile, HfApi

ROLLOUT_DIGEST = "73b07439099d945ab97d894eedc831c48d2a4aa5fa20edd0d3295ad42785068d"
PREFIX = f"rollout/{ROLLOUT_DIGEST}"
FILES = (
    "usr/local/lib/python3.12/dist-packages",
    "opt/vllm_patches",
    "opt/nccl_compat",
    "opt/gpt_oss_text_tool_parser.py",
    "opt/gpt_oss_reasoning_parser.py",
)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare(bucket):
    reference = f"docker://public.ecr.aws/whitecircle/halo@sha256:{ROLLOUT_DIGEST}"
    api = HfApi()
    with TemporaryDirectory(prefix="halo-runtime-prestage-") as name:
        work = Path(name)
        layout = f"{work / 'image'}:rollout"
        archive = work / "runtime.tar.gz"
        subprocess.run(
            ["skopeo", "--override-arch", "amd64", "copy", reference, f"oci:{layout}"],
            check=True,
        )
        subprocess.run(
            [
                "umoci",
                "unpack",
                "--rootless",
                "--image",
                layout,
                str(work / "unpacked"),
            ],
            check=True,
        )
        subprocess.run(
            [
                "tar",
                "-I",
                "gzip -1",
                "-cf",
                str(archive),
                "-C",
                str(work / "unpacked/rootfs"),
                *FILES,
            ],
            check=True,
        )
        key = f"{PREFIX}/{archive.name}"
        metadata = {
            "image_digest": ROLLOUT_DIGEST,
            "sha256": digest(archive),
            "size": archive.stat().st_size,
        }
        api.batch_bucket_files(bucket, add=[(archive, key)])
        if not any(
            isinstance(entry, BucketFile)
            and entry.path == key
            and entry.size == metadata["size"]
            for entry in api.list_bucket_tree(bucket, prefix=PREFIX)
        ):
            raise RuntimeError("The rollout archive failed the bucket inventory check")
        api.batch_bucket_files(
            bucket, add=[(json.dumps(metadata).encode(), f"{PREFIX}/ready.json")]
        )
    print(f"Verified rollout bundle for sha256:{ROLLOUT_DIGEST}", flush=True)


def configure(
    runtime, mount=Path("/base-model"), workspace=Path("/tmp/halo-rollout-runtime")
):
    source = mount / PREFIX
    metadata = json.loads((source / "ready.json").read_bytes())
    if metadata["image_digest"] != ROLLOUT_DIGEST:
        raise ValueError("Unexpected vLLM source image digest")

    workspace.mkdir(mode=0o700)
    archive = workspace / "runtime.tar.gz"
    shutil.copyfile(source / archive.name, archive)
    if (
        archive.stat().st_size != metadata["size"]
        or digest(archive) != metadata["sha256"]
    ):
        raise ValueError("The copied vLLM runtime failed its checksum")
    unpacked = workspace / "unpacked"
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(unpacked, filter="data")
    archive.unlink()

    env = workspace / "venv"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(env)
    site = env / "lib/python3.12/site-packages"
    site.rmdir()
    site.symlink_to(unpacked / FILES[0], target_is_directory=True)
    runtime.VLLM_PY = str(env / "bin/python")
    runtime.VLLM_SITE = str(site)
    runtime.VLLM_OPT = unpacked / "opt"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bucket")
    prepare(parser.parse_args().bucket)
