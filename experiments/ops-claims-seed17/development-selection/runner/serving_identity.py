"""Check export compatibility and pin non-weight inference configuration."""

import hashlib
import json
import shutil

from transformers import AutoConfig


def normalized_config(path):
    config = AutoConfig.from_pretrained(path, local_files_only=True).to_dict()
    for field in ("_name_or_path", "transformers_version", "use_cache"):
        config.pop(field, None)
    return config


def verify_config_compatibility(base, checkpoint):
    expected = normalized_config(base)
    actual = normalized_config(checkpoint)
    if expected != actual:
        keys = sorted(key for key in expected.keys() | actual.keys() if expected.get(key) != actual.get(key))
        raise ValueError(f"Checkpoint changes model configuration fields: {keys}")
    return hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()


def pin_inference_config(base, checkpoint):
    compatible = verify_config_compatibility(base, checkpoint)
    sidecars = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in checkpoint.iterdir()
        if path.is_file() and path.suffix == ".json"
    }
    shutil.copyfile(base / "config.json", checkpoint / "config.json")
    return {
        "normalized_model_config_sha256": compatible,
        "export_sidecar_sha256": sidecars,
        "served_config_sha256": hashlib.sha256((checkpoint / "config.json").read_bytes()).hexdigest(),
        "config_source": "pinned base; tokenizer pinned via explicit flag; generation defaults are vLLM",
    }


def serving_flags(runtime, model, base):
    flags = runtime.serving_args(str(model), 8000, 1, training=False)
    flags[flags.index("--dtype") + 1] = "bfloat16"
    return flags + ["--tokenizer", str(base), "--generation-config", "vllm"]
