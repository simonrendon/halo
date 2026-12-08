"""Trace capture must preserve return values and concurrent trajectory ownership."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from traced_eval import install_trace_capture


class Message:
    truncated = False
    cut_tool_calls = None
    calls_rejected = False
    refused_call_ids = ()

    def __init__(self, content):
        self.content = content

    def to_dict(self):
        return {"role": "tool", "content": self.content, "tool_call_id": self.content}


class Environment:
    def __init__(self):
        self.trajectories = {key: SimpleNamespace(messages=[Message(key)]) for key in ("a", "b")}

    def get_trajectories(self, ids):
        return [self.trajectories[key] for key in ids]

    def cleanup(self, ids):
        for key in ids:
            del self.trajectories[key]


class TraceTests(unittest.TestCase):
    def test_concurrent_capture_keeps_each_episode_and_cleans_environment(self):
        async def original(environment, key):
            await asyncio.sleep(0)
            environment.cleanup([key])
            return {"utility": 1, "scenario_id": key}

        async def run(driver, environment):
            return await asyncio.gather(*(driver.run_episode(environment, key) for key in ("a", "b")))

        with tempfile.TemporaryDirectory() as directory:
            driver = SimpleNamespace(run_episode=original)
            environment = Environment()
            journal = Path(directory) / "journal.jsonl"
            install_trace_capture(driver, journal)
            episodes = asyncio.run(run(driver, environment))
            self.assertEqual(environment.trajectories, {})
            self.assertEqual([e["tool_trace"][0]["content"] for e in episodes], ["a", "b"])
            self.assertEqual([e["utility"] for e in episodes], [1, 1])
            self.assertEqual(len([json.loads(line) for line in journal.read_text().splitlines()]), 2)
            self.assertNotIn("thinking", episodes[0]["tool_trace"][0])


if __name__ == "__main__":
    unittest.main()
