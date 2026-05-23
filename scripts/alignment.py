import json

from tqdm import tqdm

from embedding import get_similar_words
from embedding_cache import EmbeddingCache


def extract_concept_mentions(triple_file):
    with open(triple_file, "r", encoding="utf-8") as file:
        triples = json.load(file)
    concept_mentions = set()
    for triple in triples:
        concept_mentions.add(triple["concept1"])
        concept_mentions.add(triple["concept2"])
    return list(concept_mentions)


def align_concepts(
    raw_triple_file,
    target_triple_file,
    embedding_file,
    similarity_threshold,
):
    print("=== Module 3: Concept Alignment ===")
    print(f"Input file: {raw_triple_file}")
    print(f"Output file: {target_triple_file}")

    cache_manager = EmbeddingCache(cache_file=embedding_file)
    concept_mentions = extract_concept_mentions(raw_triple_file)
    print(f"Extracted {len(concept_mentions)} concept mentions")

    vocab_embeddings_dict = cache_manager.get_concept_embeddings(
        set(concept_mentions),
        show_progress=True,
    )
    vocab_embeddings = {key: value.tolist() for key, value in vocab_embeddings_dict.items()}

    similar_words_map = {}
    active_mentions = list(concept_mentions)

    with tqdm(total=len(concept_mentions), desc="Concept Alignment") as progress:
        for concept in list(active_mentions):
            if concept not in vocab_embeddings:
                progress.update(1)
                continue

            similar_words = get_similar_words(
                vocab_embeddings[concept],
                vocab_embeddings,
                threshold=similarity_threshold,
            )
            for similar_word, _ in similar_words:
                if similar_word == concept or similar_word not in active_mentions:
                    continue
                print(f"{similar_word} -> {concept}")
                similar_words_map[similar_word] = concept
                active_mentions.remove(similar_word)
                vocab_embeddings.pop(similar_word, None)

            progress.update(1)

    with open(raw_triple_file, "r", encoding="utf-8") as file:
        triples = json.load(file)

    raw_triples_count = len(triples)
    for triple in triples:
        concept1 = triple["concept1"]
        concept2 = triple["concept2"]
        triple["concept1"] = similar_words_map.get(concept1, concept1)
        triple["concept2"] = similar_words_map.get(concept2, concept2)

    triples = [triple for triple in triples if triple["concept1"] != triple["concept2"]]

    with open(target_triple_file, "w", encoding="utf-8") as file:
        json.dump(triples, file, ensure_ascii=False, indent=4)

    print("Concept Alignment complete")
    print(f"  - Raw triples: {raw_triples_count}")
    print(f"  - Aligned triples: {len(triples)}")
    print(f"  - Saved to: {target_triple_file}")
