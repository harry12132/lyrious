import json
import unittest
from unittest.mock import patch

from lyrious.brain import OllamaBrain


class FakeResponse:
    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        return iter(self.lines)


class OllamaBrainTests(unittest.TestCase):
    def setUp(self):
        self.brain = OllamaBrain(
            "http://127.0.0.1:11434/api/chat",
            "qwen3:4b",
            max_response_tokens=192,
            context_tokens=4096,
        )

    @patch("lyrious.brain.urlopen")
    def test_streams_tokens_and_disables_thinking_by_default(self, mocked_urlopen):
        mocked_urlopen.return_value = FakeResponse([
            b'{"message":{"content":"Hello"},"done":false}\n',
            b'{"message":{"content":" there."},"done":true}\n',
        ])
        result = "".join(self.brain.stream_reply(
            [{"role": "user", "content": "Say hello"}], [], False
        ))
        self.assertEqual(result, "Hello there.")
        payload = json.loads(mocked_urlopen.call_args.args[0].data)
        self.assertTrue(payload["stream"])
        self.assertFalse(payload["think"])
        self.assertNotIn("/no_think", payload["messages"][-1]["content"])
        self.assertEqual(payload["options"]["num_predict"], 192)
        self.assertEqual(payload["options"]["num_ctx"], 4096)
        self.assertTrue(payload["messages"][-1]["content"].endswith("/no_think"))

    @patch("lyrious.brain.urlopen")
    def test_reasoning_mode_is_explicit(self, mocked_urlopen):
        mocked_urlopen.return_value = FakeResponse([
            b'{"message":{"content":"Reasoned answer"},"done":true}\n',
        ])
        list(self.brain.stream_reply(
            [{"role": "user", "content": "Work this out"}], [], True
        ))
        payload = json.loads(mocked_urlopen.call_args.args[0].data)
        self.assertTrue(payload["think"])
        self.assertEqual(payload["messages"][-1]["content"], "Work this out")


if __name__ == "__main__":
    unittest.main()
