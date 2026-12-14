# Step 5: find the chunks that best match a question.

import sys
from sentence_transformers import CrossEncoder
from step3_embed import load_model, embed_texts
from step4_store import open_collection

sys.stdout.reconfigure(encoding="utf-8")

TOP_K = 20   # default number of chunks to bring back (step 6 can change it with --k).
             # 50 was too much for a local model: slow, out of memory, and confused answers.
             # 15 was too few for a survey question: two papers' key passages ranked 19th and 20th.

# The reranker reads (question, chunk) together and scores how well they match.
# We use it only to SORT the chunks, never to throw any away (see our tests).
RERANKER_NAME = "BAAI/bge-reranker-base"

# This model's makers recommend adding this sentence before a question
# (but not before the chunks)
QUESTION_PREFIX = "Represent this sentence for searching relevant passages: "


def retrieve(collection, model, question, top_k=TOP_K):
    """Return the top_k chunks that are closest in meaning to the question."""
    # 1. Turn the question into an embedding, with the same model as the chunks
    question_embedding = embed_texts(model, [QUESTION_PREFIX + question])

    # 2. Ask the database for the closest chunks
    results = collection.query(query_embeddings=question_embedding, n_results=top_k)

    # 3. Put the results in a simple list.
    # [0] means "the results for the first question" (we only ask one)
    found = []
    for text, info, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        found.append({
            "source": info["source"],
            "page": info["page"],
            "score": 1 - distance,   # Chroma gives distance; we want similarity
            "text": text,
        })
    return found


def load_reranker():
    """Load the reranker model (downloaded the first time only)."""
    return CrossEncoder(RERANKER_NAME)


def rerank(reranker, question, chunks):
    """Return the same chunks, sorted from best to worst by the reranker."""
    # The reranker gets the plain question (no bge prefix) paired with each chunk
    pairs = [(question, chunk["text"]) for chunk in chunks]
    scores = reranker.predict(pairs)

    # Copy each chunk and add its reranker score, so the original list is untouched
    scored = []
    for chunk, score in zip(chunks, scores):
        new_chunk = dict(chunk)
        new_chunk["rerank_score"] = float(score)
        scored.append(new_chunk)

    # sorted(..., reverse=True) puts the highest score first
    return sorted(scored, key=lambda chunk: chunk["rerank_score"], reverse=True)


if __name__ == "__main__":
    collection = open_collection()
    model = load_model()

    while True:   # keep asking until you press Enter on an empty line
        question = input("\nYour question (or just Enter to stop): ").strip()
        if not question:
            break
        # Show only the top 5 here, so the screen stays readable
        for number, chunk in enumerate(retrieve(collection, model, question)[:5], start=1):
            print(f"\n[{number}] score {chunk['score']:.2f} | {chunk['source']}, page {chunk['page']}")
            print(chunk["text"][:300] + "...")   # show only the beginning
