from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from researchmate.agent import AgentResult
from researchmate.chat_store import ChatStore

APP_PATH = str(Path(__file__).resolve().parents[2] / "app.py")


class TestResearchMateAppUI(unittest.TestCase):
    def test_initial_load_clear_domain_chat_and_reload_persistence(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir, patch(
            "researchmate.vector_store.DEFAULT_PERSIST_DIRECTORY", Path(tmp_dir)
        ), patch(
            "researchmate.rag_index.DEFAULT_PERSIST_DIRECTORY", Path(tmp_dir)
        ), patch(
            "researchmate.chat_store.DEFAULT_CHAT_DB_PATH", Path(tmp_dir) / "chat_history.db"
        ), patch.dict(
            "os.environ", {"GROQ_API_KEY": "test-key"}
        ), patch(
            "researchmate.run_research_agent"
        ) as mock_agent:
            mock_agent.return_value = AgentResult(
                answer="Ensemble classifiers detect phishing URLs accurately [1].",
                domain="Cybersecurity",
                local_search_called=True,
                api_search_called=False,
                top_local_similarity=0.91,
                similarity_threshold=0.70,
                local_chunks=[
                    {
                        "title": "PhishDetect",
                        "url": "https://example.org/phishdetect",
                        "year": "2026",
                        "source": "PubMed",
                        "chunk_index": 0,
                        "chunk_count": 2,
                        "chunk_text": "Ensemble classifiers detect phishing URLs.",
                        "similarity_score": 0.91,
                    }
                ],
                sources=[
                    {
                        "title": "PhishDetect",
                        "url": "https://example.org/phishdetect",
                        "doi": "10.1000/phish",
                        "year": "2026",
                        "source": "PubMed",
                        "origin": "Local domain index",
                    }
                ],
                tool_trace=[
                    {
                        "tool": "search_local_domain_index",
                        "arguments": {"query": "How do phishing classifiers work?"},
                        "summary": "Retrieved 1 chunk(s) from Cybersecurity.",
                    }
                ],
            )

            at = AppTest.from_file(APP_PATH, default_timeout=30).run()
            self.assertFalse(at.exception)

            at.chat_input[0].set_value("How do phishing classifiers detect phishing attacks?").run()
            self.assertFalse(at.exception)
            markdown_text = "\n".join(el.value for el in at.markdown)
            caption_text = "\n".join(el.value for el in at.caption)
            self.assertIn("Ensemble classifiers detect phishing URLs accurately", markdown_text)
            self.assertIn("PhishDetect", markdown_text)
            self.assertIn("API tool called: No", caption_text)

            with ChatStore(Path(tmp_dir) / "chat_history.db") as store:
                convs = store.list_conversations()
                self.assertEqual(len(convs), 1)
                self.assertEqual(convs[0]["message_count"], 2)

            # Simulate browser reload with a brand-new AppTest session against the same chat_history.db
            reloaded = AppTest.from_file(APP_PATH, default_timeout=30).run()
            self.assertFalse(reloaded.exception)
            reloaded_markdown = "\n".join(el.value for el in reloaded.markdown)
            self.assertIn("How do phishing classifiers detect phishing attacks?", reloaded_markdown)
            self.assertIn("Ensemble classifiers detect phishing URLs accurately", reloaded_markdown)
            self.assertIn("PhishDetect", reloaded_markdown)

    def test_generic_summary_question_does_not_ask_for_domain(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir, patch(
            "researchmate.vector_store.DEFAULT_PERSIST_DIRECTORY", Path(tmp_dir)
        ), patch(
            "researchmate.rag_index.DEFAULT_PERSIST_DIRECTORY", Path(tmp_dir)
        ), patch(
            "researchmate.chat_store.DEFAULT_CHAT_DB_PATH", Path(tmp_dir) / "chat_history.db"
        ), patch.dict(
            "os.environ", {"GROQ_API_KEY": "test-key"}
        ), patch(
            "researchmate.run_generic_agent"
        ) as mock_generic:
            mock_generic.return_value = AgentResult(
                answer="Here is a quick summary of our conversation.",
                domain="General",
                local_search_called=False,
                api_search_called=False,
                tool_trace=[
                    {
                        "tool": "general_conversation",
                        "arguments": {"question": "Give me a summary"},
                        "summary": "Answered generic/follow-up prompt directly without a domain database search.",
                    }
                ],
            )
            at = AppTest.from_file(APP_PATH, default_timeout=30).run()
            at.chat_input[0].set_value("Give me a summary").run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.warning), 0)
            markdown_text = "\n".join(el.value for el in at.markdown)
            caption_text = "\n".join(el.value for el in at.caption)
            self.assertIn("Here is a quick summary of our conversation.", markdown_text)
            self.assertIn("General conversation", caption_text)

    def test_ambiguous_question_shows_domain_picker(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir, patch(
            "researchmate.vector_store.DEFAULT_PERSIST_DIRECTORY", Path(tmp_dir)
        ), patch(
            "researchmate.rag_index.DEFAULT_PERSIST_DIRECTORY", Path(tmp_dir)
        ), patch(
            "researchmate.chat_store.DEFAULT_CHAT_DB_PATH", Path(tmp_dir) / "chat_history.db"
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=30).run()
            at.chat_input[0].set_value("How does soil nitrogen affect wheat yield?").run()
            self.assertFalse(at.exception)
            self.assertGreaterEqual(len(at.warning), 1)
            self.assertGreaterEqual(len(at.selectbox), 1)

    def test_create_new_domain_shows_are_you_sure_for_similar_name_and_allows_distinct(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir, patch(
            "researchmate.vector_store.DEFAULT_PERSIST_DIRECTORY", Path(tmp_dir)
        ), patch(
            "researchmate.rag_index.DEFAULT_PERSIST_DIRECTORY", Path(tmp_dir)
        ), patch(
            "researchmate.chat_store.DEFAULT_CHAT_DB_PATH", Path(tmp_dir) / "chat_history.db"
        ), patch(
            "researchmate.domains.DEFAULT_DOMAINS_PATH", Path(tmp_dir) / "domains_config.json"
        ), patch.dict(
            "os.environ", {"GROQ_API_KEY": "test-key"}
        ), patch(
            "researchmate.run_research_agent"
        ) as mock_agent:
            mock_agent.return_value = AgentResult(
                answer="Quantum batteries use collective entanglement to charge faster [1].",
                domain="Quantum Batteries",
                local_search_called=True,
                api_search_called=True,
                top_local_similarity=0.0,
                similarity_threshold=0.70,
                sources=[
                    {
                        "title": "Quantum Battery Survey",
                        "url": "https://example.org/qbat",
                        "doi": "10.1000/qbat",
                        "year": "2026",
                        "source": "OpenAlex",
                        "origin": "Academic API search",
                    }
                ],
                tool_trace=[
                    {
                        "tool": "search_academic_apis",
                        "arguments": {"query": "How do quantum batteries work?"},
                        "summary": "Fetched 1 paper(s); added 1 new paper(s).",
                    }
                ],
            )

            at = AppTest.from_file(APP_PATH, default_timeout=30).run()
            at.chat_input[0].set_value("How do quantum batteries work?").run()
            self.assertFalse(at.exception)

            # Proposing a domain similar to Biomedical AI should trigger "Are you sure?"
            at.text_input[0].input("AI in Medicine")
            check_btn = next(b for b in at.button if "Check & create domain" in b.label)
            check_btn.click().run()
            self.assertFalse(at.exception)
            warnings_text = "\n".join(w.value for w in at.warning)
            self.assertIn("Biomedical AI", warnings_text)
            self.assertTrue(any("Yes, create 'AI in Medicine'" in b.label for b in at.button))

            # Cancel, then create a genuinely distinct new domain ("Quantum Batteries")
            cancel_btn = next(b for b in at.button if b.label == "Cancel")
            cancel_btn.click().run()
            at.text_input[0].input("Quantum Batteries")
            check_btn = next(b for b in at.button if "Check & create domain" in b.label)
            check_btn.click().run()
            self.assertFalse(at.exception)
            markdown_text = "\n".join(el.value for el in at.markdown)
            self.assertIn("Quantum batteries use collective entanglement", markdown_text)
            self.assertTrue((Path(tmp_dir) / "domains_config.json").exists())


if __name__ == "__main__":
    unittest.main()
