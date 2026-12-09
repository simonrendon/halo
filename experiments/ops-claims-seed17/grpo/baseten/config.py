"""Baseten Training Job config for Halo calibrated GRPO warm-start from sft-82 on 8x H200."""

from truss.base import truss_config
from truss_train import definitions

BASE_IMAGE = "cr.hf.co/simrendo/halo-trainer:pinned"

training_runtime = definitions.Runtime(
    start_commands=[
        "python run_calibrated_grpo_from_sft82.py",
    ],
    environment_variables={
        "HF_TOKEN": definitions.SecretReference(name="hf_token"),
        "OPENROUTER_API_KEY": definitions.SecretReference(name="openrouter_api_key"),
        "HALO_TRAIN_BUDGET_SECONDS": "7200",
        "HALO_CAL_GRPO_RUN_ID": "seed-17-sft82-calibrated-grpo-v1",
    },
    cache_config=definitions.CacheConfig(enabled=True),
)

training_compute = definitions.Compute(
    node_count=1,
    accelerator=truss_config.AcceleratorSpec(
        accelerator=truss_config.Accelerator.H200,
        count=8,
    ),
)

training_job = definitions.TrainingJob(
    image=definitions.Image(base_image=BASE_IMAGE),
    compute=training_compute,
    runtime=training_runtime,
)

training_project = definitions.TrainingProject(
    name="halo-ops-claims-sft82-calibrated-grpo",
    job=training_job,
)
