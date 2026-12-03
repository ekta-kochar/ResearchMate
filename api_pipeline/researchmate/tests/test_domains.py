from pathlib import Path
import tempfile
import unittest

from researchmate.domains import (
    DOMAIN_COLLECTIONS,
    DOMAIN_KEYWORDS,
    classify_paper_domain,
    find_similar_domains,
    get_domain_collections,
    is_generic_query,
    register_domain,
    route_query_domain,
    score_domains,
    suggest_domain_keywords,
)


class TestDomains(unittest.TestCase):
    def test_three_domains_and_collections_configured(self):
        self.assertEqual(
            set(DOMAIN_COLLECTIONS),
            {"Biomedical AI", "NLP/LLM", "Cybersecurity"},
        )
        self.assertEqual(set(DOMAIN_KEYWORDS), set(DOMAIN_COLLECTIONS))

    def test_routes_clear_biomedical_ai_question(self):
        routing = route_query_domain("How does medical imaging AI improve radiology diagnosis?")
        self.assertTrue(routing["confident"])
        self.assertEqual(routing["domain"], "Biomedical AI")

    def test_routes_clear_nlp_llm_question(self):
        routing = route_query_domain("How do large language models use retrieval augmented generation?")
        self.assertTrue(routing["confident"])
        self.assertEqual(routing["domain"], "NLP/LLM")

    def test_routes_clear_cybersecurity_question(self):
        routing = route_query_domain("What techniques detect phishing and ransomware attacks?")
        self.assertTrue(routing["confident"])
        self.assertEqual(routing["domain"], "Cybersecurity")

    def test_ambiguous_or_unrelated_question_requires_manual_pick(self):
        unrelated = route_query_domain("How does soil moisture affect wheat yield?")
        self.assertFalse(unrelated["confident"])
        self.assertIsNone(unrelated["domain"])

        overlapping = route_query_domain(
            "How do large language models detect phishing in biomedical ai medical imaging?"
        )
        self.assertFalse(overlapping["confident"])
        self.assertIsNone(overlapping["domain"])
        self.assertGreaterEqual(len(overlapping["candidates"]), 2)

    def test_classify_paper_domain_rejects_unrelated_paper(self):
        climate_paper = {
            "title": "Climate Change and Agriculture",
            "abstract": "Effects of rainfall variability on crop yields.",
            "keywords": ["climate change", "agriculture"],
        }
        self.assertIsNone(classify_paper_domain(climate_paper))

        bio_paper = {
            "title": "Deep learning in medicine for clinical decision support",
            "abstract": "Radiology AI models for medical diagnosis.",
            "keywords": ["medical ai"],
        }
        self.assertEqual(classify_paper_domain(bio_paper), "Biomedical AI")

    def test_generic_and_followup_queries_detected_without_catching_research_topics(self):
        for prompt in (
            "Give me a summary",
            "Hii",
            "Hellooo!",
            "Hey there",
            "Good morning!",
            "How are you?",
            "What's up?",
            "Thank you so much",
            "Got it, makes sense",
            "Ok bye",
            "Hello, what can you do?",
            "Make it shorter",
            "In bullet points",
        ):
            self.assertTrue(is_generic_query(prompt, has_history=False), f"Expected generic: {prompt}")

        for prompt in (
            "Explain that in simpler words",
            "List the sources and URLs",
            "What about the limitations?",
            "Which paper was published first?",
            "Give me an example",
        ):
            self.assertTrue(is_generic_query(prompt, has_history=True), f"Expected follow-up generic: {prompt}")

        for research_prompt in (
            "How does soil nitrogen affect wheat yield?",
            "What causes ocean acidification in coral reefs?",
            "What AI methods detect diabetic retinopathy in medical imaging?",
        ):
            self.assertFalse(is_generic_query(research_prompt, has_history=False))
            self.assertFalse(is_generic_query(research_prompt, has_history=True))

    def test_find_similar_domains_flags_resembling_domains(self):
        bio_hits = find_similar_domains("AI in Medicine")
        self.assertTrue(any(item["domain"] == "Biomedical AI" for item in bio_hits))

        nlp_hits = find_similar_domains("LLM Agents")
        self.assertTrue(any(item["domain"] == "NLP/LLM" for item in nlp_hits))

        sec_hits = find_similar_domains("Cyber Defense")
        self.assertTrue(any(item["domain"] == "Cybersecurity" for item in sec_hits))

        self.assertEqual(find_similar_domains("Quantum Computing"), [])
        self.assertEqual(find_similar_domains("Climate and Agriculture"), [])

    def test_register_custom_domain_persists_and_routes_future_queries(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg = Path(tmp_dir) / "domains_config.json"
            keywords = suggest_domain_keywords(
                "Quantum Computing",
                question="How do superconducting qubits reduce quantum error rates?",
                llm_client=None,
            )
            created = register_domain(
                "Quantum Computing",
                keywords=keywords,
                domains_path=cfg,
            )
            self.assertEqual(created["domain"], "Quantum Computing")
            self.assertEqual(created["collection"], "researchmate_domain_quantum_computing")
            self.assertEqual(created["chunk_collection"], "researchmate_domain_quantum_computing_chunks")

            collections = get_domain_collections(domains_path=cfg)
            self.assertIn("Quantum Computing", collections)

            routed = route_query_domain(
                "How does quantum computing error correction work?",
                domains_path=cfg,
            )
            self.assertTrue(routed["confident"])
            self.assertEqual(routed["domain"], "Quantum Computing")

            with self.assertRaisesRegex(ValueError, "already exists"):
                register_domain("quantum computing", domains_path=cfg)


if __name__ == "__main__":
    unittest.main()
