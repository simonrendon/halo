"""Run the experimental trainer with per-rank loss-mask accounting at the loss call."""

import json
import os
import time
from pathlib import Path

from halo.runtime.consensus import rank_consensus
from halo.trainers.metrics.token_metrics import effective_loss_mask
from scripts.training.grpo import environmental


class TokenAccountingTrainer(environmental.DistributedAsyncEnvironmentalGRPOTrainer):
    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        if not model.training:
            return super().compute_loss(
                model, inputs, return_outputs, num_items_in_batch
            )
        mask = effective_loss_mask(inputs)
        if mask is None:
            raise RuntimeError(
                "Expected an environmental GRPO loss mask for token accounting"
            )
        tokens = mask.sum()
        loss = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        directory = Path(self.args.output_dir) / "token-accounting"
        directory.mkdir(parents=True, exist_ok=True)
        rank = int(os.environ["RANK"])
        with (directory / f"rank-{rank}.jsonl").open("a") as file:
            file.write(
                json.dumps(
                    {
                        "step": self.state.global_step + 1,
                        "loss_mask_tokens": int(tokens.item()),
                    }
                )
                + "\n"
            )
        return loss


class RegisteredTimingTrainer(TokenAccountingTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._save_times = []
        self._eval_times = []

    def evaluate(self, *args, **kwargs):
        start = time.monotonic()
        result = super().evaluate(*args, **kwargs)
        self._eval_times.append(time.monotonic() - start)
        return result

    def _save_checkpoint(self, model, trial):
        from registered_timing import GATE_STEP, forecast

        start = time.monotonic()
        super()._save_checkpoint(model, trial)
        self._save_times.append(time.monotonic() - start)
        if self.state.global_step != GATE_STEP:
            return

        stop = False
        if self.is_world_process_zero():
            directory = Path(self.args.output_dir).parent
            try:
                receipt = json.loads((directory / "published-15.json").read_bytes())
                timings = {
                    "step": [
                        row["step_time"]
                        for row in self.state.log_history
                        if "step_time" in row
                    ],
                    "eval": self._eval_times,
                    "save": self._save_times,
                }
                elapsed = time.monotonic() - float(os.environ["HALO_CLAIMS_GATE_START"])
                decision = forecast(
                    self.args,
                    timings,
                    elapsed,
                    first_publish_seconds=receipt["seconds"],
                )
            except (ValueError, OSError, KeyError) as error:
                decision = {"continue_training": False, "reason": str(error)}
            stop = not decision["continue_training"]
            temporary = directory / "timing-gate.tmp"
            try:
                temporary.write_text(json.dumps(decision) + "\n")
                temporary.replace(directory / "timing-gate.json")
            except OSError as error:
                stop = True
                decision = {"continue_training": False, "reason": str(error)}
            print(f"Registered timing gate: {json.dumps(decision)}", flush=True)
        if rank_consensus(stop).any_ok:
            self.control.should_training_stop = True


if __name__ == "__main__":
    environmental.DistributedAsyncEnvironmentalGRPOTrainer = (
        RegisteredTimingTrainer
        if os.environ.get("HALO_CLAIMS_GATE_START")
        else TokenAccountingTrainer
    )
    environmental.main()
