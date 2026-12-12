"""CiteRight - paths and run settings shared by every notebook.

Everything that decides WHERE a file is and WHETHER a step is recomputed lives here,
so the notebooks never contain a hard-coded "/content/drive/..." path.

    MODE = "frozen"  load every result that already exists, compute only what is missing (default)
    MODE = "full"    recompute everything from scratch (needs the corpus and about 8 GPU hours)
    CHECK = True     recompute the cheap steps into results/_check/ and compare them with the
                     frozen files; the frozen files are never overwritten

The three settings can also be given as environment variables before importing this file:
CITERIGHT_MODE, CITERIGHT_CHECK=1, CITERIGHT_ROOT.
"""

import hashlib
import json
import math
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Run settings
# ---------------------------------------------------------------------------
MODE = os.environ.get("CITERIGHT_MODE", "frozen")
CHECK = os.environ.get("CITERIGHT_CHECK", "0") == "1"
assert MODE in ("frozen", "full"), "MODE must be 'frozen' or 'full'"

# ---------------------------------------------------------------------------
# 2. Where the project is: the folder that contains this file
#    (Colab: /content/drive/MyDrive/citeright_repo, local: the cloned repository)
# ---------------------------------------------------------------------------
IN_COLAB = "google.colab" in sys.modules
ROOT = Path(os.environ.get("CITERIGHT_ROOT", Path(__file__).resolve().parent))

DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
CHECK_DIR = RESULTS / "_check"

# ---------------------------------------------------------------------------
# 3. Data files (inputs of the notebooks)
# ---------------------------------------------------------------------------
# Corpus (only needed in MODE="full"; produced by data_prep/, about 2.7 GB, not in the repo)
CORPUS_PATH = DATA / "corpus" / "corpus_cs_cl_lg_clean.jsonl"

# Retrieval index (notebook 1) - large files, hosted outside GitHub
INDEX_DIR = DATA / "index"
CHUNKS_PATH = INDEX_DIR / "chunks.jsonl"
EMBEDDINGS_PATH = INDEX_DIR / "chunk_embeddings.npy"
CHUNK_IDS_PATH = INDEX_DIR / "chunk_ids.json"

# QASPER evaluation set (notebook 3)
EVAL_DIR = DATA / "eval"
EVAL_SET_PATH = EVAL_DIR / "eval_set.json"
EVAL_PAPERS_PATH = EVAL_DIR / "eval_papers.json"
QASPER_IDS_PATH = EVAL_DIR / "qasper_ids.json"

# Generated RAG answers (notebooks 3 and 6). FROZEN: the human labels point to these sentences.
ANSWERS_DIR = DATA / "answers"
RAG_VARIANTS = ["V1", "V2", "V2k8", "V2b"]


def answers_path(variant):
    return ANSWERS_DIR / ("answers_" + variant + ".json")


# Verifier training data (notebook 4)
VERIFIER_DIR = DATA / "verifier"
VERIFIER_TRAIN = VERIFIER_DIR / "verifier_train.jsonl"
VERIFIER_VAL = VERIFIER_DIR / "verifier_val.jsonl"
VERIFIER_TEST = VERIFIER_DIR / "verifier_test.jsonl"
VERIFIER_RAW_DIR = VERIFIER_DIR / "raw"
SYNTHETIC_RAW = VERIFIER_RAW_DIR / "synthetic_raw.jsonl"
QA_RAW = VERIFIER_RAW_DIR / "verifier_qa_raw.jsonl"
PERTURBED_RAW = VERIFIER_RAW_DIR / "verifier_perturbed_raw.jsonl"
QWEN_ANSWERS_RAW = VERIFIER_RAW_DIR / "verifier_qwen_answers.jsonl"
JUDGED_RAW = VERIFIER_RAW_DIR / "verifier_judged_raw.jsonl"

# Human labels (notebook 6)
HUMAN_DIR = DATA / "human_labels"
HUMAN_ITEMS_PATH = HUMAN_DIR / "human_label_items.jsonl"
HUMAN_LABELS_CSV = HUMAN_DIR / "human_labels.csv"

# Benchmark datasets (notebook 7)
BENCH_DIR = DATA / "benchmarks"

# ---------------------------------------------------------------------------
# 4. Results (outputs of the notebooks)
# ---------------------------------------------------------------------------
RES_RAG = RESULTS / "rag"
RAG_SUMMARY = RES_RAG / "summary.json"
RES_VERIFIER = RESULTS / "verifier"
RES_BENCH = RESULTS / "benchmarks"
BENCH_SCORES = RES_BENCH / "bench_scores"
RES_E2E = RESULTS / "end_to_end"

# ---------------------------------------------------------------------------
# 5. Models
# ---------------------------------------------------------------------------
QWEN_ID = "Qwen/Qwen2.5-3B-Instruct"
QWEN7B_ID = "Qwen/Qwen2.5-7B-Instruct"          # teacher (notebook 4) and judge (notebook 7)
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
NLI_JUDGE = "cross-encoder/nli-deberta-v3-base"   # metric judge (notebook 3) and baseline (notebook 7)
NLI_FILTER = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"   # data filter (notebook 4), a different model
MINICHECK = "lytang/MiniCheck-Flan-T5-Large"

LORA_V1 = MODELS / "verifier_lora_v1"   # synthetic data only
LORA_V2 = MODELS / "verifier_lora_v2"   # synthetic data + SciFact train (the final verifier)

# A local copy of Qwen avoids a 6 GB download in every session. The first folder that exists is used.
_QWEN_COPIES = [MODELS / "qwen2.5-3b-instruct",
                Path("/content/drive/MyDrive/citeright/qwen2.5-3b-instruct")]


def qwen_source():
    for folder in _QWEN_COPIES:
        if (folder / "config.json").exists():
            return str(folder)
    return QWEN_ID   # downloaded from Hugging Face and cached


# Large files (> 100 MB, or needed with them) are not in git: they are assets of the GitHub Release.
GITHUB_REPO = "Sharankaranam/MSGAI-HS2026"
RELEASE_TAG = "v1.0"
LARGE_FILES = {   # asset name in the Release -> where it goes in the repository
    "chunks.jsonl": CHUNKS_PATH,
    "chunk_embeddings.npy": EMBEDDINGS_PATH,
    "chunk_ids.json": CHUNK_IDS_PATH,
    "verifier_lora_v1_adapter_model.safetensors": LORA_V1 / "adapter_model.safetensors",
    "verifier_lora_v2_adapter_model.safetensors": LORA_V2 / "adapter_model.safetensors",
}


def download_large_files(verbose=True):
    """Download the Release assets that are missing (index and adapter weights). Called by setup() in frozen mode."""
    import urllib.request
    for asset, target in LARGE_FILES.items():
        target = Path(target)
        if target.exists() and target.stat().st_size > 0:
            continue
        url = "https://github.com/" + GITHUB_REPO + "/releases/download/" + RELEASE_TAG + "/" + asset
        target.parent.mkdir(parents=True, exist_ok=True)
        if verbose:
            print("Downloading", asset, "from the GitHub Release ...")
        try:
            urllib.request.urlretrieve(url, str(target) + ".part")
            os.replace(str(target) + ".part", target)
        except Exception as error:
            print("  could not download", asset, "(", str(error)[:100], ") - download it by hand from", url)

# ---------------------------------------------------------------------------
# 6. Helpers: skip, write, compare
# ---------------------------------------------------------------------------
_ALL_DIRS = [DATA, RESULTS, MODELS, INDEX_DIR, EVAL_DIR, ANSWERS_DIR, VERIFIER_DIR, VERIFIER_RAW_DIR,
             HUMAN_DIR, BENCH_DIR, RES_RAG, RES_VERIFIER, RES_BENCH, BENCH_SCORES, RES_E2E]


def setup(verbose=True):
    """Create the folders and print the run settings. Call it once at the top of every notebook."""
    for folder in _ALL_DIRS:
        folder.mkdir(parents=True, exist_ok=True)
    if CHECK:
        CHECK_DIR.mkdir(parents=True, exist_ok=True)
    if MODE == "frozen":
        download_large_files(verbose)
    if verbose:
        try:
            import torch
            gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
        except ImportError:
            gpu = "torch not installed"
        print("ROOT :", ROOT)
        print("MODE :", MODE, "| CHECK:", CHECK, "| GPU:", gpu, "| Qwen from:", qwen_source())


def must_compute(*outputs, name=""):
    """True if the step has to run: MODE='full', or one of its outputs is missing.

    In CHECK mode a step whose outputs exist is NOT recomputed here; the notebooks call
    must_check() for the cheap steps they want to verify.
    """
    missing = [str(p) for p in outputs if not Path(p).exists()]
    if MODE == "full" or missing:
        if missing and MODE == "frozen":
            print("[compute]", name, "- missing:", ", ".join(Path(m).name for m in missing))
        return True
    print("[frozen] ", name, "- using the saved files")
    return False


def must_check(name=""):
    """True if a cheap step should be recomputed for comparison (CHECK mode)."""
    if CHECK:
        print("[check]  ", name, "- recomputing into results/_check/ to compare")
    return CHECK


def out_path(path):
    """Where to write an output.

    If the file already exists and CHECK is on, write to the mirror path under results/_check/
    so a frozen file is never overwritten.
    """
    path = Path(path)
    if CHECK and path.exists():
        mirror = CHECK_DIR / path.relative_to(ROOT)
        mirror.parent.mkdir(parents=True, exist_ok=True)
        return mirror
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _diff(a, b, where, tol, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b), key=str):
            if key not in a or key not in b:
                out.append(where + "/" + str(key) + ": only in one file")
            else:
                _diff(a[key], b[key], where + "/" + str(key), tol, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(where + ": length %d vs %d" % (len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            _diff(x, y, where + "[%d]" % i, tol, out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not (math.isclose(a, b, rel_tol=tol, abs_tol=tol) or (math.isnan(a) and math.isnan(b))):
            out.append(where + ": %r vs %r" % (a, b))
    elif a != b:
        out.append(where + ": %r vs %r" % (str(a)[:60], str(b)[:60]))


def compare(frozen_path, tol=1e-6, ignore=()):
    """Compare a frozen JSON file with its recomputed copy under results/_check/. Prints OK or DIFF."""
    frozen_path = Path(frozen_path)
    check_path = CHECK_DIR / frozen_path.relative_to(ROOT)
    if not check_path.exists():
        print("[compare] no recomputed copy of", frozen_path.name)
        return None
    with open(frozen_path) as f:
        a = json.load(f)
    with open(check_path) as f:
        b = json.load(f)
    diffs = []
    _diff(a, b, "", tol, diffs)
    diffs = [d for d in diffs if not any(word in d for word in ignore)]
    if diffs:
        print("[compare] DIFF", frozen_path.name, "-", len(diffs), "differences, first ones:")
        for d in diffs[:10]:
            print("    ", d)
    else:
        print("[compare] OK  ", frozen_path.name)
    return not diffs


def md5(path, chunk=1 << 20):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()
