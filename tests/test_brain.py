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
        self.assertEqual(payload["messages"][-1]["content"], "Say hello")
        self.assertEqual(payload["options"]["num_predict"], 192)
        self.assertEqual(payload["options"]["num_ctx"], 4096)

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

    def test_context_uses_latest_user_message_and_discards_leaked_assistant_turn(self):
        messages = [
            {"role": "user", "content": "Tell me the story of Bitcoin"},
            {"role": "assistant", "content": "Bitcoin is a digital currency."},
            {"role": "user", "content": "What?"},
            {
                "role": "assistant",
                "content": "Okay, the user just asked what, so I should respond to that.",
            },
            {"role": "user", "content": "Who founded ETH?"},
        ]
        prepared = self.brain._messages(messages, [], False)
        self.assertEqual(
            prepared[1:],
            [
                {"role": "user", "content": "Tell me the story of Bitcoin"},
                {"role": "assistant", "content": "Bitcoin is a digital currency."},
                {"role": "user", "content": "What?"},
                {"role": "user", "content": "Who founded ETH?"},
            ],
        )
        self.assertIn("Answer the user's latest message directly", prepared[0]["content"])
        self.assertIn("Do not output analysis", prepared[0]["content"])

    def test_context_is_bounded_to_recent_turns(self):
        messages = []
        for index in range(20):
            messages.extend([
                {"role": "user", "content": f"Question {index}"},
                {"role": "assistant", "content": f"Answer {index}"},
            ])
        prepared = self.brain._messages(messages, [], False)
        self.assertEqual(len(prepared) - 1, 12)
        self.assertEqual(prepared[-1], {"role": "user", "content": "Question 19"})


if __name__ == "__main__":
    unittest.main()
