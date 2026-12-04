import gc
import importlib.util
import json
import tempfile
from types import SimpleNamespace
import unittest

from researchmate.agent import run_generic_agent, run_research_agent
from researchmate.domains import DOMAIN_COLLECTIONS
from researchmate.rag_index import ChromaChunkIndex, get_chunk_collection_name
from researchmate.tools import (
    search_academic_apis_tool,
    search_local_domain_index,
    update_domain_database,
)
from researchmate.vector_store import ChromaPaperStore
from researchmate.tests.test_rag_index import DeterministicChunkEmbedding


class FakeCompletions:
    def __init__(self, script_steps):
        self._steps = list(script_steps)
        self.recorded_calls = []

    def create(self, **kwargs):
        self.recorded_calls.append(kwargs)
        step = self._steps.pop(0)
        tool_calls = []
        for idx, tc in enumerate(step.get("tool_calls", [])):
            tool_calls.append(
                SimpleNamespace(
                    id=f"call_{len(self.recorded_calls)}_{idx}",
                    function=SimpleNamespace(
                        name=tc["name"],
                        arguments=json.dumps(tc.get("arguments", {})),
                    ),
                )
            )
        message = SimpleNamespace(
            content=step.get("content", ""),
            tool_calls=tool_calls,
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeLLMClient:
    def __init__(self, script_steps):
        self.chat = SimpleNamespace(completions=FakeCompletions(script_steps))


@unittest.skipUnless(importlib.util.find_spec("chromadb"), "chromadb is not installed")
class TestToolsAndAgent(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.embedder = DeterministicChunkEmbedding()
        self.existing_paper = {
            "query": "phishing detection",
            "source": "Crossref",
            "source_id": "10.1000/existing",
            "title": "Phishing URL Detection Using Ensemble Models",
            "authors": ["Alice Chen"],
            "abstract": "Ensemble machine learning models accurately detect phishing URLs in real time.",
            "keywords": ["phishing", "security"],
            "year": "2026",
            "doi": "10.1000/existing",
            "url": "https://doi.org/10.1000/existing",
            "domain": "Cybersecurity",
        }
        with ChromaPaperStore(
            persist_directory=self.temp_dir.name,
            collection_name=DOMAIN_COLLECTIONS["Cybersecurity"],
            embedding_function=self.embedder,
        ) as store:
            store.upsert_records([self.existing_paper])
        with ChromaChunkIndex(
            persist_directory=self.temp_dir.name,
            collection_name=get_chunk_collection_name("Cybersecurity"),
            embedding_function=self.embedder,
        ) as index:
            index.index_papers([self.existing_paper], domain="Cybersecurity")

    def tearDown(self):
        from chromadb.api.client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
        gc.collect()
        self.temp_dir.cleanup()

    def test_update_domain_database_skips_same_doi_or_same_title_and_indexes_new(self):
        same_doi = dict(self.existing_paper)
        same_doi["title"] = "Different Title Same DOI"
        same_doi["source_id"] = "other-id"

        same_title = {
            "query": "phishing",
            "source": "OpenAlex",
            "source_id": "W999",
            "title": "phishing url detection using ensemble models!",
            "authors": ["Alice Chen"],
            "abstract": "Duplicate title without DOI.",
            "keywords": [],
            "year": "2026",
            "doi": None,
            "url": "https://example.org/dup-title",
        }

        brand_new = {
            "query": "zero trust",
            "source": "arXiv",
            "source_id": "2601.00001",
            "title": "Zero Trust Network Architecture Survey",
            "authors": ["David Kim"],
            "abstract": "Zero trust security verifies every access request across cloud workloads.",
            "keywords": ["zero trust"],
            "year": "2026",
            "doi": "10.1000/zerotrust",
            "url": "https://arxiv.org/abs/2601.00001",
        }

        summary = update_domain_database(
            domain="Cybersecurity",
            records=[same_doi, same_title, brand_new],
            persist_directory=self.temp_dir.name,
            embedding_function=self.embedder,
        )
        self.assertEqual(summary["received_count"], 3)
        self.assertEqual(summary["skipped_count"], 2)
        self.assertEqual(summary["added_count"], 1)
        self.assertGreaterEqual(summary["chunks_added"], 1)
        self.assertEqual(summary["total_papers_in_domain"], 2)

        local = search_local_domain_index(
            query="zero trust network security",
            domain="Cybersecurity",
            n_results=5,
            persist_directory=self.temp_dir.name,
            embedding_function=self.embedder,
        )
        titles = {chunk["title"] for chunk in local["chunks"]}
        self.assertIn("Zero Trust Network Architecture Survey", titles)

    def test_api_search_tool_cleans_returns_fields_and_updates_domain_db(self):
        def fake_searcher(query, max_results=3):
            return [
                {
                    "query": query,
                    "source": "OpenAlex",
                    "source_id": "W12345",
                    "title": "  <b>Post-Quantum</b> Cryptography Migration  ",
                    "authors": ["Dr. Eva Patel"],
                    "abstract": "<p>Post-quantum cryptography protects TLS against quantum attacks.</p>",
                    "keywords": "cryptography; security",
                    "year": "2026-03-01",
                    "doi": "https://doi.org/10.1000/PQC",
                    "url": "https://doi.org/10.1000/pqc",
                }
            ]

        result = search_academic_apis_tool(
            query="post-quantum cryptography",
            domain="Cybersecurity",
            max_results=2,
            persist_directory=self.temp_dir.name,
            embedding_function=self.embedder,
            searcher=fake_searcher,
        )
        self.assertEqual(len(result["papers"]), 1)
        paper = result["papers"][0]
        self.assertEqual(paper["title"], "Post-Quantum Cryptography Migration")
        self.assertEqual(paper["abstract"], "Post-Quantum Cryptography Migration" if False else "Post-quantum cryptography protects TLS against quantum attacks.")
        self.assertEqual(paper["authors"], ["Dr. Eva Patel"])
        self.assertEqual(paper["year"], "2026")
        self.assertEqual(paper["doi"], "10.1000/pqc")
        self.assertEqual(paper["url"], "https://doi.org/10.1000/pqc")
        self.assertEqual(result["database_update"]["added_count"], 1)

    def test_agent_answers_from_local_chunks_without_calling_api(self):
        fake_llm = FakeLLMClient(
            [
                {
                    "tool_calls": [
                        {
                            "name": "search_local_domain_index",
                            "arguments": {"query": "How do ensemble models detect phishing URLs?", "n_results": 4},
                        }
                    ]
                },
                {
                    "content": "Ensemble machine learning models detect phishing URLs in real time [1]."
                },
            ]
        )

        res = run_research_agent(
            question="How well do those models work?",
            history=[
                {"role": "user", "content": "How are phishing URLs detected?"},
                {
                    "role": "assistant",
                    "content": "One approach uses ensemble models.",
                    "sources": [{"title": self.existing_paper["title"], "url": self.existing_paper["url"]}],
                },
            ],
            conversational=True,
            domain="Cybersecurity",
            allow_api_search=True,
            persist_directory=self.temp_dir.name,
            embedding_function=self.embedder,
            llm_client=fake_llm,
        )
        self.assertTrue(res.local_search_called)
        self.assertFalse(res.api_search_called)
        self.assertGreaterEqual(res.top_local_similarity, 0.70)
        self.assertEqual(res.similarity_threshold, 0.70)
        self.assertIn("Ensemble machine learning models", res.answer)
        self.assertEqual(res.sources[0]["title"], self.existing_paper["title"])
        self.assertEqual(res.sources[0]["url"], self.existing_paper["url"])
        request_messages = fake_llm.chat.completions.recorded_calls[0]["messages"]
        self.assertIn("continue from what was already discussed", request_messages[0]["content"])
        self.assertIn(self.existing_paper["url"], request_messages[2]["content"])
        self.assertEqual(request_messages[3]["content"], "How well do those models work?")

    def test_agent_calls_api_tool_when_local_papers_are_not_enough(self):
        def fake_searcher(query, max_results=3):
            return [
                {
                    "query": query,
                    "source": "PubMed",
                    "source_id": "55555",
                    "title": "Zero-Trust Microsegmentation for Hospitals",
                    "authors": ["N. Rao"],
                    "abstract": "Microsegmentation limits lateral movement during ransomware incidents.",
                    "keywords": ["zero trust", "ransomware"],
                    "year": "2026",
                    "doi": "10.1000/microseg",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/55555/",
                }
            ]

        fake_llm = FakeLLMClient(
            [
                {
                    "tool_calls": [
                        {
                            "name": "search_local_domain_index",
                            "arguments": {"query": "How does zero-trust microsegmentation stop ransomware?"},
                        }
                    ]
                },
                {
                    "tool_calls": [
                        {
                            "name": "search_academic_apis",
                            "arguments": {"query": "How does zero-trust microsegmentation stop ransomware?"},
                        }
                    ]
                },
                {
                    "content": "Microsegmentation limits lateral movement during ransomware incidents [1]."
                },
            ]
        )

        res = run_research_agent(
            question="How does zero-trust microsegmentation stop ransomware?",
            domain="Cybersecurity",
            allow_api_search=True,
            persist_directory=self.temp_dir.name,
            embedding_function=self.embedder,
            llm_client=fake_llm,
            api_searcher=fake_searcher,
        )
        self.assertTrue(res.local_search_called)
        self.assertTrue(res.api_search_called)
        self.assertLess(res.top_local_similarity, 0.70)
        self.assertIsNotNone(res.db_update)
        self.assertEqual(res.db_update["added_count"], 1)
        self.assertEqual(res.sources[0]["title"], "Zero-Trust Microsegmentation for Hospitals")
        self.assertEqual(res.sources[0]["url"], "https://pubmed.ncbi.nlm.nih.gov/55555/")

    def test_threshold_forces_api_when_below_0_70_even_if_llm_skips_tool(self):
        def fake_searcher(query, max_results=3):
            return [
                {
                    "query": query,
                    "source": "PubMed",
                    "source_id": "77777",
                    "title": "Ransomware Containment via Microsegmentation",
                    "authors": ["S. Lin"],
                    "abstract": "Containment blocks lateral ransomware propagation.",
                    "keywords": ["ransomware"],
                    "year": "2026",
                    "doi": "10.1000/ransom777",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/77777/",
                }
            ]

        fake_llm = FakeLLMClient(
            [
                {
                    "tool_calls": [
                        {
                            "name": "search_local_domain_index",
                            "arguments": {"query": "ransomware microsegmentation"},
                        }
                    ]
                },
                # Simulate model omitting tool call even though similarity < 0.70
                {"content": "Trying to answer without API."},
                {"content": "Containment blocks lateral ransomware propagation [1]."},
            ]
        )

        res = run_research_agent(
            question="How does microsegmentation stop ransomware?",
            domain="Cybersecurity",
            allow_api_search=True,
            similarity_threshold=0.70,
            persist_directory=self.temp_dir.name,
            embedding_function=self.embedder,
            llm_client=fake_llm,
            api_searcher=fake_searcher,
        )
        self.assertTrue(res.local_search_called)
        self.assertLess(res.top_local_similarity, 0.70)
        self.assertTrue(res.api_search_called)
        self.assertIn("Containment blocks lateral ransomware propagation", res.answer)

    def test_generic_agent_summarizes_history_without_db_or_api_calls(self):
        fake_llm = FakeLLMClient(
            [{"content": "Summary: Ensemble models detect phishing URLs using lexical features."}]
        )
        history = [
            {"role": "user", "content": "How are phishing URLs detected?"},
            {
                "role": "assistant",
                "content": "Ensemble classifiers inspect URL lexical features [1].",
                "sources": [{"title": "PhishDetect", "url": "https://example.org/phish"}],
            },
        ]
        res = run_generic_agent("Give me a summary", history=history, llm_client=fake_llm)
        self.assertEqual(res.domain, "General")
        self.assertFalse(res.local_search_called)
        self.assertFalse(res.api_search_called)
        self.assertIn("Summary:", res.answer)
        sent_messages = fake_llm.chat.completions.recorded_calls[0]["messages"]
        self.assertIn("PhishDetect", sent_messages[2]["content"])


if __name__ == "__main__":
    unittest.main()
