import numpy as np
from langchain_community.embeddings import DashScopeEmbeddings

from settings import get_embedding_api_key


def get_single_embedding(text, model="text-embedding-v3"):
    embeddings = DashScopeEmbeddings(
        model=model,
        dashscope_api_key=get_embedding_api_key(),
    )
    return embeddings.embed_query(text)


def get_similar_words(
    target_embedding,
    vocab_embeddings,
    threshold,
):
    similar_words = []
    target_emb = np.array(target_embedding)
    target_norm = np.linalg.norm(target_emb)
    if target_norm == 0:
        return similar_words

    for word, embedding in vocab_embeddings.items():
        vocab_emb = np.array(embedding)
        if np.array_equal(vocab_emb, target_emb):
            continue
        vocab_norm = np.linalg.norm(vocab_emb)
        if vocab_norm == 0:
            continue
        similarity = float(np.dot(vocab_emb, target_emb) / (vocab_norm * target_norm))
        if similarity > threshold:
            similar_words.append((word, similarity))
    return similar_words
