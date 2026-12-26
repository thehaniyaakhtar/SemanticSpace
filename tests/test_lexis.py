import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from streamlit.testing.v1 import AppTest

from analogy import find_analogy
from clustering import cluster_words
from contextual_movement import analyze_contextual_movement
from similarity import calculate_similarity, find_similar_words, prepare_embedding_data


def fake_embedding(sentence, word, occurrence=0):
    """River banks point one way and money banks another."""
    about_water = any(w in sentence.lower() for w in ("river", "water", "boat"))
    noise = np.random.default_rng(len(sentence)).normal(0, 0.05, 768)
    noise[0 if about_water else 1] += 5
    return noise


class SemanticSpaceTests(unittest.TestCase):
    def test_related_words_are_close(self):
        self.assertAlmostEqual(calculate_similarity("king", "king"), 1)
        self.assertGreater(calculate_similarity("king", "queen"), calculate_similarity("king", "battery"))
        self.assertNotIn("river", [word for word, _ in find_similar_words("river", 5)])

    def test_the_classic_analogy_works(self):
        self.assertEqual(find_analogy("king", "man", "woman", top_n=1)[0][0], "queen")

    def test_every_word_is_in_one_cluster(self):
        clusters, _, _ = cluster_words(6)
        self.assertEqual(sorted(w for group in clusters.values() for w in group), prepare_embedding_data()[0])

    def test_unknown_words_are_rejected(self):
        with self.assertRaises(ValueError):
            find_similar_words("zzz")

    def test_movement_is_measured_from_the_first_context(self):
        records = [{"sentence": "a"}, {"sentence": "b"}]
        result = analyze_contextual_movement(records, [[1, 0], [0, 1]])
        self.assertEqual([round(r["cosine_similarity"], 6) for r in result], [1, 0])


class PageTests(unittest.TestCase):
    def test_app_opens_and_contextual_lab_runs(self):
        bert = ModuleType("contextual_embeddings")
        bert.get_contextual_embedding = fake_embedding
        with patch.dict(sys.modules, contextual_embeddings=bert):
            sys.modules.pop("context_visualization", None)
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            next(b for b in app.button if b.label == "Analyze contexts").click().run()
        self.assertFalse(app.exception)
        self.assertEqual([e.value for e in app.error], [])
        self.assertTrue(any("How similar" in m.value for m in app.markdown))


if __name__ == "__main__":
    unittest.main()
