# ruff: noqa: PLC0415
"""Preserve public conversation/tool messages around the frozen evaluation driver."""

import copy
import json
import sys
from pathlib import Path


class TracedEnvironment:
    def __init__(self, environment):
        self.environment = environment
        self.messages = None

    def __getattr__(self, name):
        return getattr(self.environment, name)

    def cleanup(self, ids):
        trajectories = self.environment.get_trajectories(ids)
        if len(trajectories) != 1:
            raise ValueError("Expected one trajectory per evaluation episode")
        self.messages = []
        for message in trajectories[0].messages:
            record = message.to_dict()
            record.update(
                truncated=message.truncated,
                cut_tool_calls=message.cut_tool_calls,
                calls_rejected=message.calls_rejected,
                refused_call_ids=list(message.refused_call_ids),
            )
            self.messages.append(copy.deepcopy(record))
        self.environment.cleanup(ids)


def install_trace_capture(driver, journal):
    original = driver.run_episode

    async def traced_run_episode(environment, *args, **kwargs):
        proxy = TracedEnvironment(environment)
        episode = await original(proxy, *args, **kwargs)
        if proxy.messages is None:
            raise RuntimeError("Frozen evaluator did not clean up its trajectory")
        episode["tool_trace"] = proxy.messages
        with journal.open("a") as stream:
            stream.write(json.dumps(episode) + "\n")
        return episode

    driver.run_episode = traced_run_episode


def main():
    from scripts.environments.inference import eval_ops_arena as driver

    destination = Path(sys.argv[sys.argv.index("--out") + 1])
    destination.mkdir(parents=True, exist_ok=True)
    install_trace_capture(driver, destination / "completed-episodes-journal.jsonl")
    driver.main()


if __name__ == "__main__":
    main()
