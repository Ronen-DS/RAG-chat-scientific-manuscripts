import sys
from collections import Counter              # counts how often things appear
from step1_extract import PDF_FOLDER, extract_pages   # reuse our Lesson 1 code

sys.stdout.reconfigure(encoding="utf-8")

CHUNK_SIZE = 150   # words in each chunk
OVERLAP = 30       # words shared by neighbouring chunks


def clean_pages(pages):
    """Remove lines that repeat on many pages, such as journal headers."""
    # Count how many pages each line appears on.
    # set() makes a line count only once per page.
    line_counts = Counter()
    for page in pages:
        lines = [line.strip() for line in page["text"].splitlines()]
        line_counts.update(set(lines))

    cleaned = []
    for page in pages:
        kept_lines = []
        for line in page["text"].splitlines():
            line = line.strip()
            # Keep a line only if it is on fewer than half of the pages
            if line_counts[line] < len(pages) / 2:
                kept_lines.append(line)

        text = " ".join(kept_lines)
        # Some PDFs store "fi" and "fl" as one symbol; turn them into letters
        text = text.replace("ﬁ", "fi").replace("ﬂ", "fl")
        cleaned.append({"source": page["source"], "page": page["page"], "text": text})
    return cleaned


def chunk_pages(pages):
    """Cut each page into chunks of CHUNK_SIZE words that overlap a little."""
    chunks = []
    step = CHUNK_SIZE - OVERLAP   # how far we move forward each time
    for page in pages:
        words = page["text"].split()
        for start in range(0, len(words), step):
            chunks.append({
                "source": page["source"],
                "page": page["page"],
                "text": " ".join(words[start:start + CHUNK_SIZE]),
            })
            # Stop once this chunk has reached the end of the page
            if start + CHUNK_SIZE >= len(words):
                break
    return chunks


if __name__ == "__main__":
    all_chunks = []
    for pdf_path in sorted(PDF_FOLDER.glob("*.pdf")):
        pages = clean_pages(extract_pages(pdf_path))
        chunks = chunk_pages(pages)
        all_chunks.extend(chunks)
        print(f"{pdf_path.name}: {len(chunks)} chunks")

    print(f"\nTotal: {len(all_chunks)} chunks")

    # Look at two neighbouring chunks to see the overlap
    for chunk in all_chunks[10:12]:
        print(f"\n--- {chunk['source']}, page {chunk['page']} ---")
        print(chunk["text"])


