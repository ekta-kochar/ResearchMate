from pathlib import Path
import tempfile
import unittest

from researchmate.chat_store import ChatStore


class TestChatStore(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "chat_history.db"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_create_append_auto_title_and_persistence_round_trip(self):
        with ChatStore(self.db_path) as store:
            conv_id = store.create_conversation(primary_domain="Cybersecurity")
            store.append_message(
                conv_id,
                {
                    "role": "user",
                    "content": "What machine learning methods detect phishing URLs?",
                    "domain": "Cybersecurity",
                },
            )
            store.append_message(
                conv_id,
                {
                    "role": "assistant",
                    "content": "Supervised DNNs and ensemble classifiers detect phishing URLs [1].",
                    "domain": "Cybersecurity",
                    "local_search_called": True,
                    "api_search_called": False,
                    "top_local_similarity": 0.82,
                    "similarity_threshold": 0.70,
                    "sources": [
                        {
                            "title": "PhishDetect",
                            "url": "https://example.org/phishdetect",
                            "year": "2026",
                            "origin": "Local domain index",
                        }
                    ],
                    "tool_trace": [
                        {
                            "tool": "search_local_domain_index",
                            "arguments": {"query": "phishing URLs"},
                            "summary": "Retrieved 6 chunks.",
                        }
                    ],
                },
            )

        with ChatStore(self.db_path) as reopened:
            conversations = reopened.list_conversations()
            self.assertEqual(len(conversations), 1)
            self.assertEqual(
                conversations[0]["title"],
                "What machine learning methods detect phishing URLs?",
            )
            self.assertEqual(conversations[0]["message_count"], 2)

            messages = reopened.get_messages(conv_id)
            self.assertEqual(len(messages), 2)
            self.assertEqual(messages[0]["role"], "user")
            self.assertEqual(messages[1]["top_local_similarity"], 0.82)
            self.assertFalse(messages[1]["api_search_called"])
            self.assertEqual(messages[1]["sources"][0]["title"], "PhishDetect")

            md = reopened.export_markdown(conv_id)
            self.assertIn("# What machine learning methods detect phishing URLs?", md)
            self.assertIn("[PhishDetect](https://example.org/phishdetect)", md)

    def test_rename_and_delete_conversation_cascades_messages(self):
        with ChatStore(self.db_path) as store:
            conv_id = store.create_conversation()
            store.append_message(conv_id, {"role": "user", "content": "Hello"})
            store.rename_conversation(conv_id, "Phishing study notes")
            conv = store.get_conversation(conv_id)
            self.assertEqual(conv["title"], "Phishing study notes")

            store.delete_conversation(conv_id)
            self.assertIsNone(store.get_conversation(conv_id))
            self.assertEqual(store.get_messages(conv_id), [])


if __name__ == "__main__":
    unittest.main()
