# Chat with your scientific manuscripts: a local RAG

Ask questions about a folder of scientific PDFs and get answers written **only from those papers**.
Everything runs on your own computer: free, no API key, and your papers never leave your machine.

![How the RAG works](docs/rag_pipeline.svg)

## What is a RAG?

**RAG** stands for **Retrieval-Augmented Generation**. Instead of asking a language model a question
from memory, we first **retrieve** the most relevant pieces of your papers, then let the model
**generate** an answer from those pieces only.

- **R (Retrieval), steps 1 to 5:** small, fast models find the text that matches your question.
- **G (Generation), step 6:** a larger language model reads that text and writes the answer.

## How it works

| Step | File | What it does | Tool |
|---|---|---|---|
| 1. Extract | `step1_extract.py` | Reads the text of every PDF, page by page | PyMuPDF |
| 2. Chunk | `step2_chunk.py` | Removes repeated headers, cuts the text into **chunks** of 150 words that overlap by 30 words | plain Python |
| 3. Embed | `step3_embed.py` | Turns each chunk into a list of numbers that captures its meaning (an *embedding*) | `BAAI/bge-small-en-v1.5` |
| 4. Store | `step4_store.py` | Saves chunks and embeddings in a local database; only new or changed PDFs are processed | Chroma |
| 5. Retrieve | `step5_retrieve.py` | Embeds your question and finds the **K** chunks closest in meaning | Chroma + `bge-small` |
| 6. Answer | `step6_answer.py` | Sends the K chunks and your question to a local language model, which writes the answer | `qwen3:4b-instruct` via Ollama |

A **chunk** is one 150-word piece of a paper. In the prompt sent to the language model, each chunk is
called a *passage* (a more natural word for the model), but it is the same thing.

## Installation

Tested on Windows 11 with Python 3.14, on a laptop with 16 GB RAM and no graphics card (CPU only).

1. **Get the code and install the Python packages:**
   ```
   git clone <this repository's URL>
   cd <the repository folder>
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   On macOS or Linux, activate the environment with `source .venv/bin/activate` instead.

2. **Install Ollama**, the free program that runs language models locally, from
   [ollama.com](https://ollama.com). Then download the model (about 2.5 GB):
   ```
   ollama pull qwen3:4b-instruct
   ```

3. **Add your papers:** copy your PDF files into the `scientific_pdf_files/` folder.

## Usage

**Build the database** (first time, and again whenever you add, change or remove a PDF):
```
python step4_store.py
```
The first run also downloads the embedding model (about 130 MB).

**Ask a question:**
```
python step6_answer.py --k 20
```
Type your question when asked. The answer is printed and saved in the `answers/` folder,
for example `answers/answer_K20_qwen3-4b-instruct.md`.

### The `--k` argument

`--k` sets **how many chunks** are retrieved and given to the language model.

| Command | Meaning |
|---|---|
| `python step6_answer.py` | Uses the default, **K = 20** |
| `python step6_answer.py --k 10` | Gives the model 10 chunks |
| `python step6_answer.py --help` | Shows all options |

There is no single best K: it depends on **your question** and **your papers**, so try a few values.

| Kind of question | Example | Suggested K |
|---|---|---|
| Narrow, about one fact | "Which aligner did paper X use?" | about 5 |
| One topic across papers | "Which papers used ATAC-seq?" | about 10 to 20 |
| A survey of everything | "Which analyses were done in all papers?" | 20 or more |

**Why not just use a large K?** More chunks mean more text for the model to read: answers get
slower, use more memory, and a small local model starts to lose track of which chunk came from which
paper. With the 8,192-token context set in `step6_answer.py`, about **25 chunks** fit; for more,
raise `NUM_CTX` in `step6_answer.py`, which needs more memory.

**Why not a small K?** Retrieval is imperfect: relevant chunks are often ranked below irrelevant ones
(see below). In our tests, two papers' key chunks were ranked 19th and 20th, so **K = 15 would have
lost them**.

## Example

Seven immunology and genomics papers, `qwen3:4b-instruct`, K = 20, on a laptop CPU:

```
python step6_answer.py --k 20
Your question: Which computational analyses and/or omics data have been analyzed?
  tokens read: 6075, tokens written: 784, time: 9.5 minutes
```

The answer (shortened):

> **Omics data analyzed**
> - RNA-seq (low-input RNA sequencing) [1]
> - ATAC-seq (chromatin accessibility profiling) [1]
> - ChIPmentation (epigenome profiling with an antibody against the H3K4me2 mark) [1]
> - CRISPR screening data (genome-wide fitness and FACS-based screens, in vivo CROP-seq, combinatorial screens) [2, 10, 12, 20]
>
> **Computational analyses performed**
> - Genome-wide association study (GWAS) analysis of genotyping data [7]
> - Machine learning prediction of response to BCG vaccination [7]
> - Variance partitioning across data modalities [7]
> - Clustering (e.g., DBScan, tSNE) to identify cell clusters [16]
> - Motif enrichment analysis for marker peaks [15]
> - Gene-regulatory network inference using DNA sequence motifs and genomic proximity [15]
> - ...
>
> **Cited passages**
> [1] EMS114615.pdf, page 2 · [7] PIIS1074761323005368.pdf, page 15 · [10] nihms-1898606.pdf, page 49 · [15] EMS114615.pdf, page 18 · [16] nihms-819844.pdf, page 14 · ...

The code turns each `[n]` into a paper and page, so every claim can be checked in the PDF.
Checked by hand, about 80% of the citations pointed to the right chunk; for example, one fact about
CRISPR screens cites a statistics checklist instead of the chunk that lists the screens. Two of the
seven papers are missing from the answer because none of their chunks made the top 20 for this question.

## What I learned building it

These experiments shaped the design. They used 7 immunology and genomics papers and the question
*"Which computational analyses and/or omics data have been analyzed?"*

**1. Similarity scores are not confidence scores.** With K = 5, only 2 of the 7 papers appeared, and
useful chunks and junk (reference lists, checklists) all scored between 0.70 and 0.74. Even across
the top 35 chunks, the scores spanned only 0.05, so no score threshold could separate good chunks
from junk.

**2. A reranker did not help here.** A reranker rescores each (question, chunk) pair. Two were tested:
- `ms-marco-MiniLM-L-6-v2` (trained on web searches) ranked reference lists above detailed methods text.
- `bge-reranker-base` was better at the top, but gave several key methods chunks a score of 0.00.

Used only to *sort* the chunks, reranking made the answer **lose** two papers, because the small
model paid most attention to the chunks it read first. So reranking was dropped from step 6.
The functions remain in `step5_retrieve.py` for experimenting.

**3. Retrieval was not the weakest link: generation was.** Given 50 chunks, `qwen3:8b` copied the same
list under three different papers, attributed methods to the wrong paper, and cited nothing.
One answer took tens of minutes on a laptop CPU, and the second run was stopped for lack of memory.

**4. Check which model version you download.** Ollama's plain `qwen3:4b` is a "thinking" model: about
85% of its output was hidden reasoning. Switching to `qwen3:4b-instruct`, which answers directly:

| Model | Tokens written | Time per answer | Citations |
|---|---|---|---|
| `qwen3:4b` (thinking), K = 25 | 2,936 | 24.2 min | none |
| `qwen3:4b-instruct`, K = 20 | 784 | 9.5 min | about 80% correct |

**5. Check citations before trusting them.** The thinking versions of Qwen3 (4B and 8B) ignored the rule to
cite like `[3]`, and their notes even numbered the chunks differently from the prompt. The instruct
model cites, but about 1 in 5 citations points to the wrong chunk, and it still ignores some rules
(organising by paper, marking facts found only in reference lists).

**6. Context costs memory.** Each token of context needs about 144 KB of working memory in an 8B model,
far more than the text itself. Halving the context from 16,384 to 8,192 tokens saved 1.2 GB.

## Limitations and ideas for improvement

- **Small local model:** answers are useful but rougher than those of large cloud models, and citations
  are unreliable. Swapping the model is a one-line change (`MODEL` in `step6_answer.py`).
- **Questions about many papers:** the model sees at most about 25 chunks. One idea is to ask the model
  about **one paper at a time**: then the code, not the model, knows which paper each fact comes from.
- **Reference lists** make up a large share of the retrieved chunks. They were kept on purpose (a tool
  cited in the references was usually used in the paper), but they take space that could hold
  methods text.
- **Scanned PDFs** (images without a text layer) are skipped, because step 1 only reads text.

## Project structure

```
step1_extract.py       read text from the PDFs
step2_chunk.py         clean the text and cut it into chunks
step3_embed.py         turn chunks into embeddings
step4_store.py         save everything in the Chroma database
step5_retrieve.py      find the K chunks closest to a question
step6_answer.py        write the answer with a local language model
requirements.txt       Python packages to install
LICENSE                MIT license
docs/rag_pipeline.svg  the diagram above
scientific_pdf_files/  put your PDFs here (not uploaded to GitHub)
```

## Note on the papers

The PDFs used during development are not included: published papers are usually copyrighted.
Add your own papers to `scientific_pdf_files/`.

## License

The code is released under the [MIT License](LICENSE).
