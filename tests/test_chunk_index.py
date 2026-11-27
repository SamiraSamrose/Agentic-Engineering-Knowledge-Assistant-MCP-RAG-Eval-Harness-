import unittest
import numpy as np
from kassist.chunking import FixedWindowChunker, LLMChunker, StructureChunker
from kassist.embeddings import HashingEmbedder
from kassist.fusion import rrf
from kassist.index import BM25Index, VectorIndex
from kassist.resilience import CircuitBreaker, LRUCache
from tests.helpers import small_world


class ChunkTests(unittest.TestCase):
    def setUp(self):
        self.doc = small_world()[0][0]

    def test_structure_prefix_carries_entity(self):
        for c in StructureChunker().chunk(self.doc):
            self.assertIn(self.doc.service, c.index_text)
        self.assertGreaterEqual(len(StructureChunker().chunk(self.doc)), 3)

    def test_fixed_covers_all_words(self):
        n = sum(len(c.text.split()) for c in FixedWindowChunker(40).chunk(self.doc))
        self.assertEqual(n, len(self.doc.text.split()))

    def test_llm_chunker_success_and_fallbacks(self):
        class Good:
            def generate_json(self, p): return [{"heading": "all", "text": self.doc.text}]
        g = Good(); g.doc = self.doc
        ch = LLMChunker(g); self.assertEqual(len(ch.chunk(self.doc)), 1); self.assertEqual(ch.fallbacks, 0)

        class Lossy:  # drops most of the document -> coverage check must reject it
            def generate_json(self, p): return [{"heading": "x", "text": "tiny"}]
        class Boom:
            def generate_json(self, p): raise TimeoutError("vertex timeout")
        class Garbage:
            def generate_json(self, p): return {"not": "a list"}
        for bad in (Lossy(), Boom(), Garbage()):
            ch = LLMChunker(bad)
            out = ch.chunk(self.doc)
            self.assertEqual(ch.fallbacks, 1)
            self.assertEqual([c.chunk_id for c in out], [c.chunk_id for c in StructureChunker().chunk(self.doc)])


class IndexTests(unittest.TestCase):
    def test_embedder_is_finite_and_normalised(self):
        v = HashingEmbedder(256).embed(["port port port", "", "a b c d e f g"])
        self.assertTrue(np.isfinite(v).all())
        self.assertAlmostEqual(float(np.linalg.norm(v[0])), 1.0, places=5)

    def test_bm25_exact_term(self):
        idx = BM25Index(["alpha beta", "gamma delta", "alpha gamma gamma"])
        self.assertEqual(idx.search("delta", 3)[0][0], 1)
        self.assertEqual(idx.search("zzz", 3), [])

    def test_vector_index_self_match(self):
        m = HashingEmbedder(128).embed(["one two", "three four", "five six"])
        self.assertEqual(VectorIndex(m).search(m[1:2], 1)[0][0][0], 1)

    def test_rrf_prefers_consensus(self):
        self.assertEqual(rrf([[1, 2, 3], [3, 1, 4]])[0][0], 1)


class ResilienceTests(unittest.TestCase):
    def test_breaker_opens_and_half_opens(self):
        t = [0.0]
        b = CircuitBreaker(threshold=3, cooldown_s=10, clock=lambda: t[0])
        for _ in range(3): b.record_failure()
        self.assertFalse(b.allow())
        t[0] = 11.0
        self.assertTrue(b.allow())
        b.record_success(); self.assertTrue(b.allow()); self.assertEqual(b.failures, 0)

    def test_lru_eviction(self):
        c = LRUCache(2); c.put("a", 1); c.put("b", 2); c.get("a"); c.put("c", 3)
        self.assertIsNone(c.get("b")); self.assertEqual(c.get("a"), 1)


if __name__ == "__main__":
    unittest.main()
