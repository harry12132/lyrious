import tempfile
import unittest
from pathlib import Path

from lyrious.memory import Store


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp_dir.name) / "test.sqlite3")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_messages_are_returned_in_conversation_order(self):
        self.store.add_message("user", "Hello")
        self.store.add_message("assistant", "Hi")
        self.assertEqual(
            self.store.recent_messages(),
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
            ],
        )

    def test_memories_can_be_created_listed_and_deleted(self):
        memory_id = self.store.add_memory("Prefers concise explanations")
        memories = self.store.list_memories()
        self.assertEqual(len(memories), 1)
        self.assertEqual(memories[0]["content"], "Prefers concise explanations")
        self.assertTrue(self.store.delete_memory(memory_id))
        self.assertEqual(self.store.list_memories(), [])
        self.assertFalse(self.store.delete_memory(memory_id))

    def test_history_can_be_cleared_without_deleting_memories(self):
        self.store.add_message("user", "Remember this conversation")
        self.store.add_memory("Keep this preference")
        self.store.clear_history()
        self.assertEqual(self.store.recent_messages(), [])
        self.assertEqual(len(self.store.list_memories()), 1)


if __name__ == "__main__":
    unittest.main()
