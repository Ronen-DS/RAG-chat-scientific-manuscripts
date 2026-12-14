# Step 1: read every PDF in a folder and pull out the text, page by page.

import sys                 # lets us change how Python prints
from pathlib import Path   # helps us work with files and folders
import pymupdf             # reads PDF files

# Let Windows print special characters (Greek letters, symbols) without crashing
sys.stdout.reconfigure(encoding="utf-8")

PDF_FOLDER = Path("scientific_pdf_files")


def extract_pages(pdf_path):
    """Return a list with one dictionary per page of the PDF."""
    pages = []
    with pymupdf.open(pdf_path) as doc:
        # start=1 because people count pages from 1, but Python counts from 0
        for page_number, page in enumerate(doc, start=1):
            pages.append({
                "source": pdf_path.name,    # which paper the text came from
                "page": page_number,        # which page it was on
                "text": page.get_text(),    # the text itself
            })
    return pages


# This part only runs when you run this file directly
if __name__ == "__main__":
    for pdf_path in sorted(PDF_FOLDER.glob("*.pdf")):
        pages = extract_pages(pdf_path)
        total_characters = sum(len(page["text"]) for page in pages)
        print(f"{pdf_path.name}: {len(pages)} pages, {total_characters} characters")

    # Look closely at one page (from the last paper in the list)
    print("\n--- Sample: first 1000 characters of page 2 ---")
    print(pages[1]["text"][:1000])
