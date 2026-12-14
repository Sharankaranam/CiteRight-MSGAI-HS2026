"""CiteRight - the demo with its own web page.

Nothing of the system is changed or repeated here: retrieval, prompt, generation, verifier, threshold and
filter are the functions of app.py. This file only

  - serves the web page of demo/web/ (the main address leads to it),
  - gives that page a small JSON interface (/ui/api/...) to the same functions,
  - uses Gradio for the web server and the temporary public link.

A question can take minutes the first time (both models are loaded), so each request becomes a job that the
page asks about every half second. Jobs run one at a time: there is one GPU.

Run (from the repository folder `citeright/`):
    python demo/web_app.py            # local URL
    python demo/web_app.py --share    # + temporary public link (default on Colab)
The options are those of app.py.
"""

import argparse
import os
import tempfile
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import app as core   # demo/app.py
import config

WEB = Path(__file__).resolve().parent / "web"
MAX_UPLOAD = 100 * 1024 * 1024
KEEP_JOBS = 200


# ---------------------------------------------------------------------------
# The models are loaded once, also when several people use the page at the same time
# ---------------------------------------------------------------------------
_LOAD_LOCK = threading.RLock()


def _load_once(load):
    def wrapper():
        with _LOAD_LOCK:
            return load()
    return wrapper


core.embedder = _load_once(core.embedder)
core.generator = _load_once(core.generator)
core.verifier = _load_once(core.verifier)


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------
_JOBS = {}
_WORKER = ThreadPoolExecutor(max_workers=1)


class Job:
    def __init__(self):
        self.id = uuid.uuid4().hex
        self.start = time.time()
        self.stage, self.loading = "queued", False
        self.result = self.error = self.seconds = None

    def at(self, stage, loading=False):
        self.stage, self.loading = stage, loading

    def view(self):
        seconds = self.seconds if self.seconds is not None else time.time() - self.start
        return {"id": self.id, "stage": self.stage, "loading": self.loading, "seconds": round(seconds, 1),
                "done": self.seconds is not None, "result": self.result, "error": self.error}


def submit(work, *args):
    job = Job()
    for old in list(_JOBS)[:max(0, len(_JOBS) - KEEP_JOBS + 1)]:
        if _JOBS[old].seconds is not None:
            del _JOBS[old]
    _JOBS[job.id] = job

    def run():
        try:
            job.result = work(job, *args)
        except Exception as error:
            traceback.print_exc()
            job.error = str(error) or type(error).__name__
        job.seconds = time.time() - job.start

    _WORKER.submit(run)
    return job.view()


# ---------------------------------------------------------------------------
# The steps of the tabs of app.py, with the result as data instead of Markdown
# ---------------------------------------------------------------------------
def rows_data(rows):
    return [{"sentence": r["sentence"], "cited": r["cited"], "decision": r["decision"],
             "score": None if r["score"] is None else round(r["score"], 3)} for r in rows]


def passages_data(passages, rows):
    # Same three states as passages_markdown() in app.py.
    used = {n for r in rows if r["decision"] == "kept" for n in r["cited"]}
    cited = {n for r in rows for n in r["cited"]}
    return [{"n": n, "text": p["text"], "title": p.get("title") or p.get("paper_id", ""),
             "section": p.get("section") or "", "link": core.arxiv_link(p.get("paper_id", "")),
             "similarity": round(p["score"], 3),
             "status": ("supports a kept sentence" if n in used else
                        "cited, not confirmed" if n in cited else "not cited")}
            for n, p in enumerate(passages, 1)]


def answer_and_verify(job, question, retrieved, title):
    texts = [p["text"] for p in retrieved]
    job.at("write", loading="gen" not in core._MODELS)
    core.generator()
    job.at("write")
    raw = core.generate_answer(question, texts, title)
    job.at("check", loading="ver" not in core._MODELS)
    final, rows = core.filter_answer(raw, texts, question)
    return {"raw": raw, "final": final, "rows": rows_data(rows), "passages": passages_data(retrieved, rows)}


def ask(job, question, source, paper_id):
    question = (question or "").strip()
    if not question:
        return {"message": "Enter a question."}
    job.at("find", loading="embed" not in core._MODELS)
    if source == core.SOURCE_PAPER:
        if not paper_id:
            return {"message": "Choose an example question first: it selects the paper."}
        retrieved = core.retrieve_in_paper(paper_id, question)
        title = core.EVAL_PAPERS[paper_id]["title"]
    else:
        retrieved = core.retrieve_in_index(question)
        title = None
    return answer_and_verify(job, question, retrieved, title)


_FILES = {}   # document id -> path of the uploaded file


def prepare(job, document):
    job.at("read", loading="embed" not in core._MODELS)
    try:
        doc = core.prepare_document(_FILES[document])
    except Exception as error:
        return {"message": "Cannot use this file: " + str(error)}
    return {"document": document, "title": doc["title"], "pages": doc["n_pages"],
            "passages": len(doc["texts"]), "seconds": round(doc["seconds"], 1)}


def ask_document(job, document, question):
    question = (question or "").strip()
    if document not in _FILES:
        return {"message": "Upload a PDF or text file first."}
    if not question:
        return {"message": "Enter a question."}
    job.at("find", loading="embed" not in core._MODELS)
    try:
        doc = core.prepare_document(_FILES[document])
    except Exception as error:
        return {"message": "Cannot use this file: " + str(error)}
    return answer_and_verify(job, question, core.retrieve_in_document(doc, question), doc["title"])


def check_answer(job, answer, passages_text, question):
    passages = core.parse_passages(passages_text or "")
    if not (answer or "").strip() or not passages:
        return {"message": "Enter an answer and at least one passage."}
    job.at("check", loading="ver" not in core._MODELS)
    final, rows = core.filter_answer(answer.strip(), passages, question or "")
    return {"raw": answer.strip(), "final": final, "rows": rows_data(rows), "passages": []}


def check_citation(job, claim, passage):
    job.at("check", loading="ver" not in core._MODELS)
    decision, score = core.check_citation(claim, passage)
    return {"message": decision} if score is None else {"decision": decision, "score": score}


def info():
    examples = []
    for label, item in core.EXAMPLES.items():
        gold = [g["text"] if g["kind"] != "unanswerable" else "(unanswerable)" for g in item["gold_answers"]]
        examples.append({"label": label, "question": item["question"], "paper_id": item["paper_id"],
                         "answerable": not item["unanswerable"], "title": core.EVAL_PAPERS[item["paper_id"]]["title"],
                         "gold": gold, "evaluation_answer": core.FROZEN_V2.get(item["question_id"], "-")})
    return {"examples": examples, "threshold": core.THRESHOLD, "abstain": core.ABSTAIN, "top_k": core.TOP_K,
            "max_pages": core.MAX_PAGES, "sources": [core.SOURCE_PAPER, core.SOURCE_INDEX]}


# ---------------------------------------------------------------------------
# Web server: routes added in front of those of Gradio, so the public link leads to this page
# ---------------------------------------------------------------------------
def routes():
    from starlette.concurrency import run_in_threadpool
    from starlette.responses import JSONResponse, RedirectResponse
    from starlette.routing import Mount, Route
    from starlette.staticfiles import StaticFiles

    def post(work, *names):
        async def endpoint(request):
            data = await request.json()
            return JSONResponse(submit(work, *[data.get(name) for name in names]))
        return endpoint

    async def get_info(request):
        return JSONResponse(await run_in_threadpool(info))

    async def get_job(request):
        job = _JOBS.get(request.path_params["id"])
        if job is None:
            return JSONResponse({"error": "This request is not known any more. Send it again."}, status_code=404)
        return JSONResponse(job.view())

    async def upload(request):
        form = await request.form()
        file = form.get("file")
        name = Path(getattr(file, "filename", "") or "").name
        if not name.lower().endswith((".pdf", ".txt", ".md")):
            return JSONResponse({"error": "Upload a PDF, TXT or MD file."}, status_code=400)
        data = await file.read()
        if len(data) > MAX_UPLOAD:
            return JSONResponse({"error": "The file is larger than 100 MB."}, status_code=400)
        document = uuid.uuid4().hex
        path = Path(tempfile.mkdtemp(prefix="citeright_")) / name
        path.write_bytes(data)
        _FILES[document] = str(path)
        return JSONResponse(submit(prepare, document))

    async def to_page(request):
        return RedirectResponse("ui/")

    return [
        Route("/", to_page),
        Route("/ui", to_page),
        Route("/ui/api/info", get_info),
        Route("/ui/api/job/{id}", get_job),
        Route("/ui/api/ask", post(ask, "question", "source", "paper_id"), methods=["POST"]),
        Route("/ui/api/document", upload, methods=["POST"]),
        Route("/ui/api/ask_document", post(ask_document, "document", "question"), methods=["POST"]),
        Route("/ui/api/check_answer", post(check_answer, "answer", "passages", "question"), methods=["POST"]),
        Route("/ui/api/check_citation", post(check_citation, "claim", "passage"), methods=["POST"]),
        Mount("/ui", StaticFiles(directory=str(WEB), html=True)),
    ]


def main():
    parser = argparse.ArgumentParser(description="CiteRight demo with its own web page")
    parser.add_argument("--share", action="store_true", help="temporary public gradio.live link")
    parser.add_argument("--generator-4bit", action="store_true",
                        help="load the answer generator in 4-bit (less memory, answers can differ from the evaluation)")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    core.GENERATOR_4BIT = args.generator_4bit
    config.setup(verbose=True)   # downloads the index and adapter weights from the Release if missing
    in_colab = config.IN_COLAB or "COLAB_RELEASE_TAG" in os.environ or os.path.isdir("/content/sample_data")

    import gradio as gr
    with gr.Blocks(title="CiteRight demo") as shell:
        pass   # the page is demo/web/
    server, local_url, share_url = shell.launch(share=args.share or in_colab, server_port=args.port,
                                                prevent_thread_lock=True)
    server.router.routes[0:0] = routes()
    url = (share_url or local_url).rstrip("/")
    print("\n" + "=" * 64)
    print("  CiteRight demo:  " + url + "/ui/")
    print("=" * 64 + "\n", flush=True)
    shell.block_thread()


if __name__ == "__main__":
    main()
