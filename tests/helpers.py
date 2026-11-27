import functools
import logging
from dataclasses import replace

logging.getLogger("kassist").setLevel(logging.CRITICAL)

from kassist.chunking import FixedWindowChunker, StructureChunker
from kassist.corpus import generate_corpus
from kassist.embeddings import HashingEmbedder
from kassist.evals.dataset import build_eval
from kassist.kb import KnowledgeBase
from kassist.pipeline import Pipeline, ablation_configs


@functools.lru_cache(maxsize=1)
def small_world(n=80):
    docs, fakes = generate_corpus(n)
    emb = HashingEmbedder(512)
    kbs = {"fixed": KnowledgeBase(docs, FixedWindowChunker(80), emb), "structure": KnowledgeBase(docs, StructureChunker(), emb)}
    qa = build_eval(docs, fakes, dev={"direct": 10, "gloss": 10, "hard": 5, "unans_fake": 5, "unans_missing": 5},
                    test={"direct": 40, "gloss": 40, "hard": 20, "unans_fake": 10, "unans_missing": 10})
    return docs, fakes, kbs, qa


def pipe(label: str, **over) -> Pipeline:
    docs, fakes, kbs, qa = small_world()
    for cfg, ch in ablation_configs(tau=0.4, tau_hi=0.9):
        if cfg.name.startswith(label):
            return Pipeline(kbs[ch], replace(cfg, **over))
    raise KeyError(label)
