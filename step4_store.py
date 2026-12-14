# Step 4: save chunks and embeddings in a database, and keep it up to date.

import hashlib             # makes a short "fingerprint" of a file
import sys
import chromadb            # the database
from step1_extract import PDF_FOLDER, extract_pages
from step2_chunk import CHUNK_SIZE, OVERLAP, clean_pages, chunk_pages
from step3_embed import MODEL_NAME, load_model, embed_texts

sys.stdout.reconfigure(encoding="utf-8")

DATABASE_FOLDER = "rag_database"   # Chroma creates this folder on your disk


def open_collection():
    """Open the database, or create it the first time."""
    client = chromadb.PersistentClient(
        path=DATABASE_FOLDER,
        settings=chromadb.Settings(anonymized_telemetry=False),   # no usage reports
    )
    # A collection is like a table. "cosine" is how it compares embeddings.
    # embedding_function=None because we make the embeddings ourselves.
    return client.get_or_create_collection(
        name="papers",
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )


def make_fingerprint(pdf_path):
    """Return a code that changes if the PDF or our settings change."""
    settings = f"{CHUNK_SIZE}-{OVERLAP}-{MODEL_NAME}"
    return hashlib.sha256(pdf_path.read_bytes() + settings.encode()).hexdigest()


def update_database(collection):
    """Make the database match the PDFs that are in the folder now."""
    # What is in the folder? {paper name: fingerprint}
    in_folder = {}
    for pdf_path in sorted(PDF_FOLDER.glob("*.pdf")):
        in_folder[pdf_path.name] = make_fingerprint(pdf_path)

    # What is already in the database? {paper name: fingerprint}
    in_database = {}
    for info in collection.get(include=["metadatas"])["metadatas"]:
        in_database[info["source"]] = info["fingerprint"]

    # 1. Delete papers that were removed or changed
    for name, fingerprint in in_database.items():
        if in_folder.get(name) != fingerprint:
            collection.delete(where={"source": name})
            print(f"Removed old version: {name}")

    # 2. Add papers that are new or changed
    model = None   # load the model only if we need it
    for name, fingerprint in in_folder.items():
        if in_database.get(name) == fingerprint:
            print(f"Already saved: {name}")
            continue   # skip to the next paper

        chunks = chunk_pages(clean_pages(extract_pages(PDF_FOLDER / name)))
        if not chunks:
            print(f"No text found (scanned PDF?): {name}")
            continue

        if model is None:
            model = load_model()
        texts = [chunk["text"] for chunk in chunks]
        collection.add(
            ids=[f"{name}-{number}" for number in range(len(chunks))],
            documents=texts,
            embeddings=embed_texts(model, texts),
            metadatas=[
                {"source": name, "page": chunk["page"], "fingerprint": fingerprint}
                for chunk in chunks
            ],
        )
        print(f"Added: {name} ({len(chunks)} chunks)")


if __name__ == "__main__":
    collection = open_collection()
    update_database(collection)
    print(f"\nThe database now holds {collection.count()} chunks")
