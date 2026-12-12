"""CiteRight - interactive demo (Gradio).

The demo runs the system evaluated in the project, step by step:

    question -> 4 passages (bge-small) -> Qwen2.5-3B answer with [n] citations
             -> LoRA v2 verifier (4-bit) on every cited sentence -> filtered answer

It uses the SAME code as the notebooks: the verifier prompt, the sentence splitting (with the
correction for citations written after the full stop), the threshold of the final verifier
(models/verifier_lora_v2/threshold.json, 0.675) and the filter of notebook 8 (uncited sentences
are removed, a sentence is kept if its verifier score is >= the threshold, "Not enough evidence."
if nothing is left).

Four tabs:
  1. Ask a question - about one of the QASPER papers of the evaluation set (the evaluated V2 system)
     or about the whole unarXive index of notebook 1 (2,954 papers, not part of the evaluation).
  2. Your own paper - upload a PDF or text file (at most 50 pages) and ask a question (not evaluated).
  3. Check an answer - paste an answer with [n] citations and its numbered passages.
  4. Check one citation - one claim and one passage.

Run (from the repository folder `citeright/`):
    python demo/app.py            # local URL
    python demo/app.py --share    # + temporary public link (default on Colab)
A CUDA GPU is needed (T4 is enough: about 10 GB with both models).
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

# The repository folder is the parent of demo/: config.py and verifier_common.py live there.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CITERIGHT_MODE", "frozen")   # the demo never recomputes or overwrites results

import numpy as np

import config
from verifier_common import (cited_numbers, is_abstention, load_qwen, qwen_support_probs,
                             read_json, split_sentences, strip_citations)

# ---------------------------------------------------------------------------
# Settings of the evaluated V2 system (notebook 3) and of the filter (notebook 8)
# ---------------------------------------------------------------------------
TOP_K = 4                    # V2: 4 retrieved passages
MAX_WORDS, MIN_WORDS = 180, 20
MAX_NEW_TOKENS = 200
SHORT = "Give a short answer (one or two sentences). "
SYSTEM_V2 = ("You answer questions about a scientific paper using ONLY the numbered passages below. " + SHORT +
             "After each claim, cite the passage you used, like [1] or [2]. "
             "If the passages do not contain the answer, reply exactly: Not enough evidence.")
THRESHOLD = read_json(config.LORA_V2 / "threshold.json")["threshold"]
ABSTAIN = "Not enough evidence."

SOURCE_PAPER = "This QASPER paper (evaluated system)"
SOURCE_INDEX = "Whole unarXive index (2,954 papers, not evaluated)"


# ---------------------------------------------------------------------------
# Models, loaded once, on first use (the page opens immediately)
# ---------------------------------------------------------------------------
_MODELS = {}
GENERATOR_4BIT = False


def embedder():
    if "embed" not in _MODELS:
        import torch
        from sentence_transformers import SentenceTransformer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _MODELS["embed"] = SentenceTransformer(config.EMBED_MODEL, device=device)
    return _MODELS["embed"]


def generator():
    # The answers of the project were generated with the fp16 model (notebook 3: load_qwen()).
    if "gen" not in _MODELS:
        _MODELS["gen"] = load_qwen(four_bit=GENERATOR_4BIT)
    return _MODELS["gen"]


def verifier():
    # The final verifier: Qwen2.5-3B 4-bit + LoRA v2 (notebook 8, "qwen_lora_v2_4bit").
    if "ver" not in _MODELS:
        _MODELS["ver"] = load_qwen(four_bit=True, adapter=config.LORA_V2)
    return _MODELS["ver"]


def score_claims(claims, passages):
    """P(supported) for each (claim, passage) pair, one-token scoring as in the notebooks."""
    if not claims:
        return []
    tokenizer, model = verifier()
    return qwen_support_probs(tokenizer, model, claims, passages)


def generate_answer(question, passages, title=None):
    """The V2 prompt of notebook 3, greedy decoding."""
    import torch
    tokenizer, model = generator()
    block = "".join("[" + str(n + 1) + "] " + t + "\n\n" for n, t in enumerate(passages))
    head = "Paper title: " + title + "\n\n" if title else ""
    messages = [{"role": "system", "content": SYSTEM_V2},
                {"role": "user", "content": head + "Passages:\n" + block + "Question: " + question}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
def make_chunks(paper):
    # Same as notebook 3: chunks of at most 180 words inside each section of a QASPER paper.
    chunks = []
    for section in paper["full_text"]:
        current = []
        for paragraph in section["paragraphs"]:
            words = paragraph.split()
            if len(current) + len(words) > MAX_WORDS and current:
                if len(current) >= MIN_WORDS:
                    chunks.append(" ".join(current))
                current = []
            while len(words) > MAX_WORDS:
                chunks.append(" ".join(words[:MAX_WORDS]))
                words = words[MAX_WORDS:]
            current = current + words
        if len(current) >= MIN_WORDS:
            chunks.append(" ".join(current))
    return chunks


_PAPER_CACHE = {}


def retrieve_in_paper(paper_id, question, k=TOP_K):
    if paper_id not in _PAPER_CACHE:
        texts = make_chunks(EVAL_PAPERS[paper_id])
        _PAPER_CACHE[paper_id] = (texts, embedder().encode(texts, normalize_embeddings=True, batch_size=64))
    texts, vectors = _PAPER_CACHE[paper_id]
    q = embedder().encode([question], normalize_embeddings=True)[0]
    best = np.argsort(vectors @ q)[::-1][:k]
    return [{"text": texts[i], "score": float(vectors[i] @ q), "paper_id": paper_id,
             "title": EVAL_PAPERS[paper_id]["title"], "section": ""} for i in best]


# ---------------------------------------------------------------------------
# Your own paper (PDF / TXT): same chunking and retrieval, NOT part of the evaluation
# ---------------------------------------------------------------------------
MAX_PAGES = 50
MAX_DOC_WORDS = 40000        # limit for text files (about 50 pages)
_DOC_CACHE = {}              # file hash -> prepared document (prepared once per file)


def _paragraphs(page_text):
    text = re.sub(r"-\n(?=[a-z])", "", page_text)         # words cut at the end of a line
    parts = re.split(r"\n\s*\n", text)                     # blank line = new paragraph
    return [" ".join(p.split()) for p in parts if p.strip()]


def chunk_page(page_text):
    """Passages of at most 180 words inside one page.

    Unlike make_chunks (QASPER papers, clean paragraphs), nothing is dropped: a PDF page often has no
    paragraph breaks, and its last few words would otherwise be lost. A short end of page (< 20 words)
    is joined to the passage before it; a short page is kept if it has at least 5 words.
    """
    words = " ".join(_paragraphs(page_text)).split()
    chunks = [words[i:i + MAX_WORDS] for i in range(0, len(words), MAX_WORDS)]
    if len(chunks) > 1 and len(chunks[-1]) < MIN_WORDS:
        last = chunks.pop()
        chunks[-1] = chunks[-1] + last
    return [" ".join(c) for c in chunks if len(c) >= 5]


def prepare_document(path):
    """Read a PDF or text file, cut it into passages (at most 180 words, inside each page), embed them."""
    import hashlib
    import time
    start = time.time()
    data = Path(path).read_bytes()
    key = hashlib.sha1(data).hexdigest()
    if key in _DOC_CACHE:
        return _DOC_CACHE[key]
    name = Path(path).name
    title = Path(path).stem
    pages = []
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(path)
        if len(reader.pages) > MAX_PAGES:
            raise ValueError("The file has %d pages; the demo accepts at most %d." % (len(reader.pages), MAX_PAGES))
        meta_title = (reader.metadata.title if reader.metadata else None) or ""
        if len(meta_title.split()) >= 3:
            title = meta_title.strip()
        pages = [page.extract_text() or "" for page in reader.pages]
    else:
        text = data.decode("utf-8", errors="replace")
        if len(text.split()) > MAX_DOC_WORDS:
            raise ValueError("The file has %d words; the demo accepts at most %d (about %d pages)."
                             % (len(text.split()), MAX_DOC_WORDS, MAX_PAGES))
        pages = [text]
    texts, page_of = [], []
    for number, page_text in enumerate(pages, 1):
        for chunk in chunk_page(page_text):
            texts.append(chunk)
            page_of.append(number)
    if not texts:
        raise ValueError("No usable text in this file (too short, or a scanned PDF without a text layer).")
    vectors = embedder().encode(texts, normalize_embeddings=True, batch_size=64)
    doc = {"title": title, "texts": texts, "pages": page_of, "vectors": vectors,
           "n_pages": len(pages), "seconds": time.time() - start}
    _DOC_CACHE[key] = doc
    return doc


def retrieve_in_document(doc, question, k=TOP_K):
    q = embedder().encode([question], normalize_embeddings=True)[0]
    best = np.argsort(doc["vectors"] @ q)[::-1][:k]
    multi_page = doc["n_pages"] > 1
    return [{"text": doc["texts"][i], "score": float(doc["vectors"][i] @ q), "paper_id": "",
             "title": doc["title"], "section": ("page " + str(doc["pages"][i])) if multi_page else ""}
            for i in best]


_INDEX = {}


def retrieve_in_index(question, k=TOP_K):
    # The index of notebook 1 (downloaded from the GitHub Release by config.setup()).
    if not _INDEX:
        for path in (config.CHUNKS_PATH, config.EMBEDDINGS_PATH):
            if not Path(path).exists():
                raise FileNotFoundError(str(path) + " is missing: run config.download_large_files()")
        with open(config.CHUNKS_PATH, encoding="utf-8") as f:
            _INDEX["chunks"] = [json.loads(line) for line in f if line.strip()]
        _INDEX["emb"] = np.load(config.EMBEDDINGS_PATH, mmap_mode="r")
        if len(_INDEX["chunks"]) != _INDEX["emb"].shape[0]:
            raise ValueError("chunks.jsonl and chunk_embeddings.npy have different lengths")
    q = embedder().encode([question], normalize_embeddings=True)[0]
    scores = _INDEX["emb"] @ q
    best = np.argsort(scores)[::-1][:k]
    out = []
    for i in best:
        c = _INDEX["chunks"][int(i)]
        out.append({"text": c["text"], "score": float(scores[int(i)]), "paper_id": c.get("paper_id", ""),
                    "title": c.get("title", ""), "section": c.get("section", "")})
    return out


# ---------------------------------------------------------------------------
# The filter of notebook 8
# ---------------------------------------------------------------------------
def claim_for(sentence, question):
    # Same as notebook 8: a very short sentence ("Yes [1].") is checked together with the question.
    claim = strip_citations(sentence)
    if len(claim.split()) < 4:
        claim = question.strip() + " Answer: " + claim
    return claim


def filter_answer(answer, passages, question=""):
    """Return (filtered answer, one row per sentence).

    Each row: sentence, cited passages, P(supported) or None, decision.
    """
    if is_abstention(answer):
        return answer, [{"sentence": answer, "cited": [], "score": None, "decision": "abstention (kept as is)"}]
    rows, claims, cited_texts = [], [], []
    for sentence in split_sentences(answer):
        numbers = cited_numbers(sentence, len(passages))
        rows.append({"sentence": sentence, "cited": numbers, "score": None, "decision": "removed: no citation"})
        if numbers:
            claims.append(claim_for(sentence, question))
            cited_texts.append("\n\n".join(passages[n - 1] for n in numbers))
    scores = iter(score_claims(claims, cited_texts))
    kept = []
    for row in rows:
        if row["cited"]:
            row["score"] = float(next(scores))
            if row["score"] >= THRESHOLD:
                row["decision"] = "kept"
                kept.append(row["sentence"])
            else:
                row["decision"] = "removed: not supported"
    return (" ".join(kept) if kept else ABSTAIN), rows


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------
def arxiv_link(paper_id):
    m = re.search(r"(\d{4}\.\d{4,5})", str(paper_id))
    return "https://arxiv.org/abs/" + m.group(1) if m else None


def rows_table(rows):
    return [[r["sentence"], ", ".join("[" + str(n) + "]" for n in r["cited"]) or "-",
             "-" if r["score"] is None else round(r["score"], 3), r["decision"]] for r in rows]


def passages_markdown(passages, rows):
    used = {n for r in rows if r["decision"] == "kept" for n in r["cited"]}
    cited = {n for r in rows for n in r["cited"]}
    parts = []
    for n, p in enumerate(passages, 1):
        status = "supports a kept sentence" if n in used else ("cited, not confirmed" if n in cited else "not cited")
        link = arxiv_link(p.get("paper_id", ""))
        source = p.get("title") or p.get("paper_id", "")
        if link:
            source = "[" + (source or link) + "](" + link + ")"
        section = (" · " + p["section"]) if p.get("section") else ""
        text = p["text"].replace("\\", "\\\\").replace("`", "\\`")
        parts.append("**[" + str(n) + "]** " + status + " · " + source + section +
                     " · similarity " + format(p["score"], ".3f") + "\n\n> " + text)
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Data of the evaluation set (small files, in git)
# ---------------------------------------------------------------------------
EVAL_SET = read_json(config.EVAL_SET_PATH)
EVAL_PAPERS = read_json(config.EVAL_PAPERS_PATH)
FROZEN_V2 = {r["question_id"]: r["answer"] for r in read_json(config.answers_path("V2"))["answers"]}


def example_label(i, item):
    kind = "unanswerable" if item["unanswerable"] else "answerable"
    title = EVAL_PAPERS[item["paper_id"]]["title"]
    return "Q%d (%s) · %s — %s" % (i + 1, kind, title[:60], item["question"])


EXAMPLES = {example_label(i, item): item for i, item in enumerate(EVAL_SET)}


# ---------------------------------------------------------------------------
# Tab callbacks
# ---------------------------------------------------------------------------
def pick_example(label):
    item = EXAMPLES[label]
    gold = [g["text"] if g["kind"] != "unanswerable" else "(unanswerable)" for g in item["gold_answers"]]
    info = ("**Paper:** " + EVAL_PAPERS[item["paper_id"]]["title"] + "  \n" +
            "**Gold answers (QASPER annotators):** " + " | ".join(gold) + "  \n" +
            "**Answer of our evaluation run (V2, before the filter):** " + FROZEN_V2.get(item["question_id"], "-"))
    return item["question"], item["paper_id"], info


def ask(question, source, paper_id):
    question = (question or "").strip()
    if not question:
        return "Enter a question.", "", [], ""
    if source == SOURCE_PAPER:
        if not paper_id:
            return "Choose an example question first: it selects the paper.", "", [], ""
        retrieved = retrieve_in_paper(paper_id, question)
        title = EVAL_PAPERS[paper_id]["title"]
    else:
        retrieved = retrieve_in_index(question)
        title = None
    texts = [p["text"] for p in retrieved]
    raw = generate_answer(question, texts, title)
    final, rows = filter_answer(raw, texts, question)
    return raw, final, rows_table(rows), passages_markdown(retrieved, rows)


def document_status(path):
    if not path:
        return ""
    try:
        doc = prepare_document(path)
    except Exception as error:
        return "**Cannot use this file:** " + str(error)
    return ("**Ready:** %s · %d page(s) · %d passages · prepared in %.1f s. Ask your question below."
            % (doc["title"], doc["n_pages"], len(doc["texts"]), doc["seconds"]))


def ask_document(path, question):
    question = (question or "").strip()
    if not path:
        return "Upload a PDF or text file first.", "", [], ""
    if not question:
        return "Enter a question.", "", [], ""
    try:
        doc = prepare_document(path)
    except Exception as error:
        return "Cannot use this file: " + str(error), "", [], ""
    retrieved = retrieve_in_document(doc, question)
    texts = [p["text"] for p in retrieved]
    raw = generate_answer(question, texts, doc["title"])
    final, rows = filter_answer(raw, texts, question)
    return raw, final, rows_table(rows), passages_markdown(retrieved, rows)


def parse_passages(text):
    # "[1] text" blocks; without numbers, one passage per non-empty line.
    found = re.findall(r"(?:^|\n)\s*\[(\d+)\]\s*(.*?)(?=\n\s*\[\d+\]|\Z)", text, re.S)
    if found:
        numbered = {int(n): t.strip() for n, t in found if t.strip()}
        return [numbered[n] for n in sorted(numbered)]
    return [line.strip() for line in text.splitlines() if line.strip()]


def check_answer(answer, passages_text, question):
    passages = parse_passages(passages_text or "")
    if not (answer or "").strip() or not passages:
        return "Enter an answer and at least one passage.", []
    final, rows = filter_answer(answer.strip(), passages, question or "")
    return final, rows_table(rows)


def check_citation(claim, passage):
    if not (claim or "").strip() or not (passage or "").strip():
        return "Enter a claim and a passage.", None
    score = float(score_claims([claim.strip()], [passage.strip()])[0])
    decision = "Supported" if score >= THRESHOLD else "Not supported"
    return decision + " (threshold " + str(THRESHOLD) + ")", round(score, 4)


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
def build_ui():
    import gradio as gr
    headers = ["Sentence", "Cites", "P(supported)", "Decision"]
    with gr.Blocks(title="CiteRight demo") as ui:
        gr.Markdown(
            "# CiteRight: checking the citations of a scientific RAG system\n"
            "Qwen2.5-3B answers with `[n]` citations, then the **LoRA v2 verifier** (4-bit) checks every cited "
            "sentence. A sentence is kept if P(supported) ≥ **" + str(THRESHOLD) + "**; uncited sentences are removed; "
            "if nothing is left, the answer becomes *" + ABSTAIN + "*  \n"
            "The first question takes about a minute (the models are loaded once).")
        with gr.Tab("Ask a question"):
            paper_state = gr.State("")
            example = gr.Dropdown(list(EXAMPLES), label="Example from the evaluation set (selects the paper)")
            info = gr.Markdown()
            question = gr.Textbox(label="Question (you can edit it)", lines=2)
            source = gr.Radio([SOURCE_PAPER, SOURCE_INDEX], value=SOURCE_PAPER, label="Passages from")
            ask_button = gr.Button("Answer and verify", variant="primary")
            raw = gr.Textbox(label="1. Answer of Qwen2.5-3B (before the verifier)", lines=3)
            final = gr.Textbox(label="2. Answer after the verifier", lines=3)
            table = gr.Dataframe(headers=headers, label="3. Decision for each sentence", wrap=True)
            evidence = gr.Markdown(label="4. Retrieved passages")
            example.change(pick_example, [example], [question, paper_state, info])
            ask_button.click(ask, [question, source, paper_state], [raw, final, table, evidence])
        with gr.Tab("Your own paper"):
            gr.Markdown(
                "Upload a paper (PDF or text, at most " + str(MAX_PAGES) + " pages) and ask a question about it. "
                "Same system as above: 4 passages, a cited answer, then the verifier.  \n"
                "*Not evaluated: text read from a PDF can be damaged (formulas, columns, tables), "
                "and scanned PDFs without a text layer cannot be read.*")
            d_file = gr.File(label="Paper (PDF, TXT or MD)", file_types=[".pdf", ".txt", ".md"], type="filepath")
            d_status = gr.Markdown()
            d_question = gr.Textbox(label="Question", lines=2)
            d_button = gr.Button("Answer and verify", variant="primary")
            d_raw = gr.Textbox(label="1. Answer of Qwen2.5-3B (before the verifier)", lines=3)
            d_final = gr.Textbox(label="2. Answer after the verifier", lines=3)
            d_table = gr.Dataframe(headers=headers, label="3. Decision for each sentence", wrap=True)
            d_evidence = gr.Markdown(label="4. Retrieved passages")
            d_file.change(document_status, [d_file], [d_status])
            d_button.click(ask_document, [d_file, d_question], [d_raw, d_final, d_table, d_evidence])
        with gr.Tab("Check an answer"):
            a_answer = gr.Textbox(label="Answer with [n] citations", lines=4,
                                  placeholder="The dataset has 29,794 articles. [2]")
            a_passages = gr.Textbox(label="Numbered passages", lines=8,
                                    placeholder="[1] First passage ...\n[2] Second passage ...")
            a_question = gr.Textbox(label="Question (optional: used for very short sentences such as 'Yes [1].')")
            a_button = gr.Button("Verify", variant="primary")
            a_final = gr.Textbox(label="Answer after the verifier", lines=3)
            a_table = gr.Dataframe(headers=headers, label="Decision for each sentence", wrap=True)
            a_button.click(check_answer, [a_answer, a_passages, a_question], [a_final, a_table])
        with gr.Tab("Check one citation"):
            c_claim = gr.Textbox(label="Claim", lines=2)
            c_passage = gr.Textbox(label="Cited passage", lines=8)
            c_button = gr.Button("Verify", variant="primary")
            c_decision = gr.Textbox(label="Decision")
            c_score = gr.Number(label="P(supported)")
            c_button.click(check_citation, [c_claim, c_passage], [c_decision, c_score])
    return ui


def main():
    global GENERATOR_4BIT
    parser = argparse.ArgumentParser(description="CiteRight demo")
    parser.add_argument("--share", action="store_true", help="temporary public gradio.live link")
    parser.add_argument("--generator-4bit", action="store_true",
                        help="load the answer generator in 4-bit (less memory, answers can differ from the evaluation)")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    GENERATOR_4BIT = args.generator_4bit
    config.setup(verbose=True)   # downloads the index and adapter weights from the Release if missing
    # "!python demo/app.py" in a Colab cell runs in a subprocess, where google.colab is not imported
    in_colab = config.IN_COLAB or "COLAB_RELEASE_TAG" in os.environ or os.path.isdir("/content/sample_data")
    build_ui().launch(share=args.share or in_colab, server_port=args.port)


if __name__ == "__main__":
    main()
