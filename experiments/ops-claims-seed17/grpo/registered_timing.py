"""Forecast the remaining registered run from its first 30 steps."""

import math
from statistics import median

GATE_STEP = 30
FORECAST_LIMIT_SECONDS = 180 * 60
GATE_LIMIT_SECONDS = 55 * 60


def forecast(config, timings, elapsed, *, first_publish_seconds):
    steps = timings["step"][5:]
    saves = timings["save"]
    evaluations = timings["eval"]
    if len(steps) != GATE_STEP - 5 or len(saves) != 2 or len(evaluations) != 2:
        raise ValueError(
            "Expected 30 steps, two saves, and two evaluations at the gate"
        )
    if any(
        not math.isfinite(value) or value <= 0
        for value in [*steps, *saves, *evaluations, elapsed, first_publish_seconds]
    ):
        raise ValueError("The timing gate needs finite positive observations")

    slow_step = sorted(steps)[math.ceil(0.9 * len(steps)) - 1]
    remaining_steps = config.max_steps - GATE_STEP
    remaining_saves = config.max_steps // config.save_steps - len(saves)
    remaining_evals = (
        config.max_steps // config.eval_steps
        + int(config.eval_on_start)
        - len(evaluations)
    )
    steps_and_saves = remaining_steps * slow_step + remaining_saves * max(saves)
    evaluations_remaining = remaining_evals * max(evaluations)
    # The second copy may still be in progress. Allow for its full duration and
    # at least one final copy after the last checkpoint, even when uploads keep up.
    publish_work = (remaining_saves + 1) * first_publish_seconds
    forecast_seconds = elapsed + max(
        steps_and_saves + evaluations_remaining + first_publish_seconds, publish_work
    )
    return {
        "continue_training": forecast_seconds <= FORECAST_LIMIT_SECONDS,
        "elapsed_seconds": elapsed,
        "forecast_seconds": forecast_seconds,
        "step_p50_seconds": median(steps),
        "step_p90_seconds": slow_step,
        "save_seconds": saves,
        "eval_seconds": evaluations,
        "first_publish_seconds": first_publish_seconds,
    }
