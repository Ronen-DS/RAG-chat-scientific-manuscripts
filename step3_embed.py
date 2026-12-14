# Step 3: turn text into embeddings (lists of numbers that capture meaning).

import sys
import time
from sentence_transformers import SentenceTransformer
from step1_extract import PDF_FOLDER, extract_pages
from step2_chunk import clean_pages, chunk_pages

sys.stdout.reconfigure(encoding="utf-8")

MODEL_NAME = "BAAI/bge-small-en-v1.5"   # a small, free model that runs on your computer


def load_model():
    """Load the embedding model (downloaded the first time only)."""
    return SentenceTransformer(MODEL_NAME)


def embed_texts(model, texts):
    """Turn a list of texts into a table of numbers, one row per text."""
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=True)


if __name__ == "__main__":
    model = load_model()

    # Part A: do similar meanings really get similar numbers?
    sentences = [
        "Macrophages engulf and destroy bacteria.",
        "Phagocytes swallow harmful microbes.",
        "The train to Vienna leaves at noon.",
    ]
    vectors = embed_texts(model, sentences)
    print("First 5 numbers of sentence 1:", vectors[0][:5])

    scores = model.similarity(vectors, vectors)   # compare every pair
    print(f"Sentence 1 and 2: {scores[0][1]:.2f}")
    print(f"Sentence 1 and 3: {scores[0][2]:.2f}")

    # Part B: embed every chunk from every paper
    all_chunks = []
    for pdf_path in sorted(PDF_FOLDER.glob("*.pdf")):
        pages = clean_pages(extract_pages(pdf_path))
        all_chunks.extend(chunk_pages(pages))

    texts = [chunk["text"] for chunk in all_chunks]
    start_time = time.time()
    embeddings = embed_texts(model, texts)
    seconds = time.time() - start_time

    print(f"Embedded {len(texts)} chunks in {seconds:.0f} seconds")
    print("Table size (rows, columns):", embeddings.shape)
