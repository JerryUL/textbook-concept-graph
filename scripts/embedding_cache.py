import fcntl
import json
import os

import numpy as np
from tqdm import tqdm

from embedding import get_single_embedding


class EmbeddingCache:
    def __init__(self, cache_file):
        self.cache_file = cache_file
        self.cache = self._load_cache()

    def _load_cache(self):
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "r", encoding="utf-8") as file:
                return json.load(file)
        return {}

    def _save_cache(self):
        lock_file = f"{self.cache_file}.lock"
        os.makedirs(os.path.dirname(self.cache_file) or ".", exist_ok=True)
        with open(lock_file, "w", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            existing_data = self._load_cache()
            merged_data = {**existing_data, **self.cache}
            temp_file = f"{self.cache_file}.tmp.{os.getpid()}"
            with open(temp_file, "w", encoding="utf-8") as file:
                json.dump(merged_data, file, ensure_ascii=False, indent=2)
            os.replace(temp_file, self.cache_file)
            self.cache = merged_data
            fcntl.flock(lock, fcntl.LOCK_UN)

    def get_concept_embeddings(self, concepts, show_progress=True):
        embeddings = {}
        missing_concepts = []

        for concept in concepts:
            if concept in self.cache:
                embeddings[concept] = np.array(self.cache[concept])
            else:
                missing_concepts.append(concept)

        if embeddings:
            print(f"  概念 embedding 缓存命中 {len(embeddings)} 个")

        if missing_concepts:
            print(f"  生成 {len(missing_concepts)} 个新概念的 embedding...")
            iterator = (
                tqdm(missing_concepts, desc="生成概念 embedding")
                if show_progress
                else missing_concepts
            )
            for concept in iterator:
                embedding = get_single_embedding(concept)
                embeddings[concept] = np.array(embedding)
                self.cache[concept] = embedding
            self._save_cache()
            print(f"  已保存到缓存: {self.cache_file}")

        return embeddings
