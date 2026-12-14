# Step 6: send the retrieved chunks and the question to a local language model
# (running in Ollama on your own computer) and get a written answer.
#
# Note: we tested sorting the chunks with a reranker first (see step5_retrieve.py),
# but it did not improve the answers, so step 6 uses the plain embedding order.

import argparse
import gc
import re
import sys
import time
from pathlib import Path
import ollama
from step3_embed import load_model
from step4_store import open_collection
from step5_retrieve import retrieve, TOP_K

# line_buffering=True: print each line right away, even when output goes to a file
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

MODEL = "qwen3:4b-instruct"  # the local model that writes the answer.
                             # qwen3:8b gave better text but was too slow and memory-hungry on a laptop.
                             # Plain "qwen3:4b" is the "Thinking" version: it always reasons to itself
                             # first (~85% of its output), which made each answer ~25 minutes.
NUM_CTX = 8192         # how many tokens the model can hold at once: prompt + passages + answer
ANSWERS_FOLDER = Path("answers")  # where the answers are saved as text files

# The instructions the model reads before every question (the "system prompt").
SYSTEM_PROMPT = """You are a research assistant helping a scientist explore their own collection of scientific papers.

You will receive numbered passages retrieved from the papers, followed by a question. The passages were found by an automatic search, so many of them will be irrelevant, such as funding statements, checklists or figure legends. Ignore any passage that does not help answer the question.

Rules:
- Answer only from the passages. Do not add facts from your own knowledge, even if you know them.
- After each fact, cite the passage numbers it comes from, like [3] or [3, 17].
- If the passages do not contain enough information to answer, say so plainly and say what is missing.
- When the question is about several papers, organise the answer by paper, using the file name as a heading.
- A tool or method cited in a paper's reference list was most likely used in that paper, so include it. If a reference list is your only evidence for it, add "(from references)" after it, so the reader knows the evidence is indirect."""


def format_passages(chunks):
    """Turn the chunks into one block of text, numbered [1], [2], ... for citing.

    In the prompt we call each chunk a "passage": a more natural word for the model.
    """
    parts = []
    for number, chunk in enumerate(chunks, start=1):
        parts.append(
            f'<passage number="{number}" source="{chunk["source"]}" page="{chunk["page"]}">\n'
            f'{chunk["text"]}\n'
            f'</passage>'
        )
    return "\n\n".join(parts)


def remove_thinking(text):
    """Remove the model's private reasoning, if any slipped into the answer.

    A safety net: our model should not think at all, but "thinking" models
    (like plain qwen3:4b) write their reasoning before a </think> marker.
    If you switch MODEL to one of those, we keep only what comes after it.
    """
    if "</think>" in text:
        text = text.split("</think>")[-1]   # [-1] = the last piece, after the marker
    return text.strip()


def ask_local_model(question, chunks):
    """Send the passages and the question to the local model and return its answer."""
    # Passages first, question last: models read long material better this way
    user_message = (
        f"<passages>\n{format_passages(chunks)}\n</passages>\n\n"
        f"Question: {question}"
    )

    start_time = time.time()
    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        options={
            # Ollama's default context is small. Anything beyond it is cut off
            # WITHOUT an error, so we set it large enough for our passages.
            "num_ctx": NUM_CTX,
            # 0 = no randomness: the same input always gives the same answer,
            # so changes we make can be compared fairly
            "temperature": 0,
        },
    )

    # How many tokens the model actually read. If it is close to NUM_CTX,
    # some passages were probably cut off.
    tokens_read = response.prompt_eval_count
    minutes = (time.time() - start_time) / 60
    print(f"  tokens read: {tokens_read}, tokens written: {response.eval_count}, time: {minutes:.1f} minutes")
    if tokens_read >= NUM_CTX - 100:
        print("  WARNING: the input filled the whole context window; some passages were cut off.")

    raw_answer = response.message.content
    if "</think>" in raw_answer:
        print("  Note: the model still wrote some thinking; it was removed from the answer.")
    return remove_thinking(raw_answer)


def cited_sources(answer, chunks):
    """List the passages the answer cites, so you can check them in the PDFs."""
    numbers = set()
    # Find every [ ... ] that holds numbers, e.g. [3] or [3, 17]
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        for piece in group.split(","):
            if piece.strip():
                numbers.add(int(piece))

    lines = []
    for number in sorted(numbers):
        if 1 <= number <= len(chunks):   # ignore numbers that are not passages
            chunk = chunks[number - 1]
            lines.append(f"[{number}] {chunk['source']}, page {chunk['page']}")
    return "\n".join(lines)


if __name__ == "__main__":
    # Read options from the command line, e.g.:  python step6_answer.py --k 15
    parser = argparse.ArgumentParser(description="Answer a question about your papers.")
    parser.add_argument(
        "--k", type=int, default=TOP_K,
        help=f"how many chunks to give the model (default: {TOP_K}). "
             "Use fewer for narrow questions, more for questions about many papers.",
    )
    args = parser.parse_args()
    if args.k < 1:
        sys.exit("--k must be at least 1.")
    k = args.k

    question = input("Your question: ").strip()

    # Find the k chunks closest in meaning to the question
    collection = open_collection()
    model = load_model()
    chunks = retrieve(collection, model, question, top_k=k)

    # We have our passages, so the embedding model and database are no longer
    # needed. Delete them and let Python give their memory back, so the
    # language model in Ollama has more room.
    del model, collection
    gc.collect()   # gc = "garbage collector": frees memory nothing uses any more

    print(f"\nAsking {MODEL} with {k} chunks... this can take a few minutes on a laptop")
    try:
        answer = ask_local_model(question, chunks)
    except ConnectionError:
        sys.exit("Could not reach Ollama. Is the Ollama app installed and running?")
    except ollama.ResponseError as error:
        sys.exit(f"Ollama error: {error.error}\n(If the model is missing, run: ollama pull {MODEL})")

    sources = cited_sources(answer, chunks)

    # Save the question, answer and sources to a file such as answers/answer_K20_qwen3-4b.md
    # (K and model are in the name, so different runs do not overwrite each other;
    #  ":" is not allowed in Windows file names, so it becomes "-")
    text = f"# Question\n{question}\n\n# Answer ({MODEL}, K={k})\n{answer}\n\n# Cited passages\n{sources}\n"
    file_name = f"answer_K{k}_{MODEL.replace(':', '-')}.md"
    ANSWERS_FOLDER.mkdir(exist_ok=True)
    (ANSWERS_FOLDER / file_name).write_text(text, encoding="utf-8")

    print("=" * 80)
    print(text)
    print(f"The answer was saved as '{ANSWERS_FOLDER / file_name}'.")
