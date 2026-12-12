# CiteRight — checking the citations of a scientific RAG system

CiteRight answers questions about scientific papers with a small open model (Qwen2.5-3B-Instruct), cites the passages it used,
and then **checks every cited sentence** with a citation verifier (Qwen2.5-3B + LoRA). Sentences whose cited passage does not
support them are removed; if nothing is left, the system answers *"Not enough evidence."*

Project of the CiteRight team, course MSGAI (HS 2026). The project lives in the `citeright/` folder of the
[MSGAI-HS2026](https://github.com/Sharankaranam/MSGAI-HS2026) repository; all paths below are relative to this folder.

```
question ──> retrieval (bge-small) ──> Qwen2.5-3B answer with [n] citations ──> verifier on each cited sentence ──> filtered answer
                                                                                (claim, cited passage) -> P(supported)
```

## Demo

An interactive demo (`demo/app.py`, Gradio) runs this system on your own questions or on your own PDF, and shows the verifier
decision for every cited sentence. It uses the final verifier (LoRA v2, 4-bit, threshold 0.675).

- **On Google Colab**: open [`demo/demo_colab.ipynb`](demo/demo_colab.ipynb) in Colab with a GPU runtime and run the three cells.
  The last cell prints a public `gradio.live` link.
- **On your own machine** (CUDA GPU, about 10 GB of GPU memory): `pip install -r requirements.txt`, then
  `python demo/app.py` from the `citeright/` folder and open http://127.0.0.1:7860.

The first start takes a few minutes (downloads and model loading); after that, answers take a few seconds.
The project was developed and run on Google Colab with an NVIDIA L4 GPU.
How to use the demo and how it works inside: [`demo/README.md`](demo/README.md).

## Main results

All numbers below are in `results/` and are reproduced by the notebooks (see *How to run*).

**RAG answers on 100 QASPER questions** (70 answerable, 30 unanswerable) — `results/rag/summary_corrected.json`

| System | Answer F1 | Abstains on unanswerable | Abstains wrongly | Sentences without citation | Citation recall (NLI) | Citation precision (NLI) |
|---|---|---|---|---|---|---|
| V1: no evidence | 0.131 | 0% | 0% | – | – | – |
| V2: 4 retrieved passages | 0.241 | 63% | 31% | 20% | 0.30 | 0.37 |
| V2k8: 8 retrieved passages | 0.248 | 67% | 24% | 27% | 0.32 | 0.42 |
| V2b: whole paper (≤6000 words) | 0.319 | 67% | 16% | 72% | 0.06 | 0.22 |

**Citation verifiers on our 117 human-labelled cited sentences** — `results/benchmarks/qasper_human_details.json`
(balanced accuracy at the threshold fixed beforehand: 0.5, or the validation threshold for the LoRA verifiers; 95% bootstrap interval)

| Verifier | Human labels | SciFact dev (300) | ms / claim | GPU memory |
|---|---|---|---|---|
| NLI DeBERTa | 0.664 [0.57, 0.75] | 0.542 | 26 | 2.2 GB |
| MiniCheck (Flan-T5-Large) | 0.821 [0.74, 0.91] | 0.806 | 127 | 4.5 GB |
| Qwen2.5-3B zero-shot | 0.825 [0.74, 0.90] | 0.803 | 71 | 9.4 GB |
| Qwen2.5-3B + LoRA v1 (synthetic data) | 0.814 [0.72, 0.90] | 0.679 | 132 | 9.5 GB |
| **Qwen2.5-3B + LoRA v2, 4-bit (ours)** | **0.843 [0.75, 0.92]** | **0.878** | 138 | 5.4 GB |
| Qwen2.5-7B-Instruct judge (4-bit) | 0.844 [0.75, 0.92] | 0.849 | 163 | 7.2 GB |

With 117 items the intervals overlap: the LLM-based verifiers are not statistically different on our data; NLI is clearly worse.
The full table (4 datasets, all thresholds) is `results/benchmarks/verifier_benchmark_all.csv`.

**End-to-end system, V2 answers** — `results/end_to_end/end_to_end_corrected.csv`

| Filter | Answer F1 | Abstains on unanswerable | Abstains wrongly | Cited sentences kept | Citation precision (NLI) | Citation precision (human) |
|---|---|---|---|---|---|---|
| none (answers as generated) | 0.241 | 63% | 31% | 64 / 64 | 0.37 | 0.72 (n=18) |
| uncited sentences removed | 0.212 | 63% | 33% | 64 / 64 | 0.37 | 0.72 (n=18) |
| + NLI DeBERTa | 0.104 | 83% | 69% | 27 | 0.86 | 0.89 (n=9) |
| + MiniCheck | 0.186 | 80% | 49% | 46 | 0.48 | 0.92 (n=13) |
| + Qwen zero-shot | 0.179 | 83% | 54% | 37 | 0.51 | 0.89 (n=9) |
| **+ LoRA v2 verifier (ours)** | 0.178 | **83%** | 53% | 39 | **0.59** | **0.92 (n=13)** |

The verifier makes the system abstain more on unanswerable questions and keeps more reliable citations, at the cost of more
wrong abstentions and a lower answer F1. The NLI metric favours the NLI filter (same model as the judge); the human numbers rest on few sentences.

**Inference speed** (L4, LoRA v2, 93 claims) — `results/end_to_end/speed_corrected.json`: one-token scoring 108 ms/claim vs 207 ms
when generating the label; 4-bit base 167 ms with 3.3 GB instead of 7.4 GB (same decision for 97.8% of claims); KV-cache prefix reuse
gives no gain here (80 distinct passages for 93 claims).

## Map of the repository

```mermaid
mindmap
  root((CiteRight))
    Code
      config.py: paths, MODE / CHECK, download of large files
      verifier_common.py: verifier prompt, sentence splitting, metrics
    data_prep: unarXive to clean corpus
      00a extract cs.CL / cs.LG
      00b number paragraphs
      00c put formulas and citations back
    notebooks
      1 index: passages + embeddings
      2 baselines: first look
      3 RAG evaluation on QASPER
      4 verifier training data
      5 LoRA training v1 / v2
      6 human labels
      7 verifier benchmarks
      8 end-to-end + speed
    data
      corpus: description only
      index: in the Release
      eval: QASPER questions
      answers: frozen RAG answers
      verifier: training data
      human_labels: 129 items, 117 labels
      benchmarks: SciFact, synthetic, human
    results
      rag
      verifier
      benchmarks
      end_to_end
    models
      verifier_lora_v1
      verifier_lora_v2
```

How the files flow between the notebooks (external sources in grey):

```mermaid
flowchart LR
    U[(unarXive 2022<br/>open subset)]:::ext --> P[data_prep 00a-00c] --> C[data/corpus<br/>clean corpus] --> N1[1 index] --> I[data/index<br/>chunks + embeddings]
    Q[(QASPER v0.3)]:::ext --> N3[3 RAG evaluation] --> A[data/answers]
    I --> N2[2 baselines]
    I --> N4[4 verifier data] --> V[data/verifier]
    T[(Qwen2.5-7B teacher)]:::ext --> N4
    V --> N5[5 LoRA training] --> M[models/verifier_lora_v1, v2]
    S[(SciFact)]:::ext --> N5
    A --> N6[6 human labels] --> H[data/human_labels]
    Q --> N6
    K[(Google Sheet<br/>labelling by the team)]:::ext --> H
    H --> N7[7 benchmarks]
    M --> N7
    S --> N7
    G[(LLM-AggreFact<br/>optional)]:::ext --> N7
    A --> N8[8 end-to-end]
    H --> N8
    M --> N8
    N3 --> R[results/]
    N7 --> R
    N8 --> R
    classDef ext fill:#eee,stroke:#999,color:#333
```

| Path | Content |
|---|---|
| `config.py` | paths, `MODE` / `CHECK` settings, download of the large files from the Release |
| `verifier_common.py` | verifier prompt and label tokens, sentence splitting, metrics (shared by all notebooks) |
| `data_prep/` | 00a-00c: unarXive archive -> cleaned cs.CL / cs.LG corpus (CPU, run once) |
| `notebooks/` | 1-8: the project, in order, with their outputs |
| `data/` | inputs and frozen intermediate files (small files in git, large ones in the Release) |
| `results/` | every result (JSON, CSV, PNG) |
| `models/` | LoRA adapters (config + threshold in git, weights in the Release) |
| `MANIFEST.json` | size and MD5 of the frozen files copied from the original project |

| Notebook | What it does | Main outputs | GPU |
|---|---|---|---|
| `data_prep/00a-00c` | extract cs.CL / cs.LG papers from unarXive, number paragraphs, put formulas / citations back into the text | `data/corpus/` | no |
| `1_build_index` | 3,000 random papers -> 173,223 passages (2,954 papers have passages) -> bge-small embeddings | `data/index/` | full mode |
| `2_baselines` | by-hand look at V1 vs V2 on 3 questions | – | yes |
| `3_rag_eval` | QASPER evaluation set, answers V1 / V2 / V2k8 / V2b, metrics | `data/answers/`, `results/rag/` | yes |
| `4_verifier_data` | verifier training data (teacher: Qwen2.5-7B) | `data/verifier/` | full mode |
| `5_train_verifier` | LoRA v1 and v2 | `models/`, `results/verifier/` | yes |
| `6_human_labels` | sample of cited sentences to label, label statistics | `data/human_labels/` | full mode |
| `7_benchmarks` | 8 verifiers on human labels, SciFact, synthetic test (+ LLM-AggreFact, optional) | `results/benchmarks/` | yes |
| `8_end_to_end` | RAG + verifier filter, speed measurements | `results/end_to_end/` | yes |

## How to run

Every notebook starts with two settings:

- `MODE = "frozen"` (default): a step whose output file exists is **loaded, not recomputed**; only missing outputs are computed.
- `MODE = "full"`: every step is recomputed (about 9-10 GPU hours, plus a new labelling round, see below).
- `CHECK = True`: the cheap steps are recomputed into `results/_check/` and compared with the frozen files (`OK` / `DIFF`); frozen files are never overwritten.

### On Google Colab

1. Copy the project into your Google Drive, at the path the notebooks expect (`MyDrive/citeright_repo`):
   ```python
   from google.colab import drive; drive.mount("/content/drive")
   !git clone --depth 1 https://github.com/Sharankaranam/MSGAI-HS2026 /content/MSGAI-HS2026
   !cp -r /content/MSGAI-HS2026/citeright /content/drive/MyDrive/citeright_repo
   ```
2. Open a notebook from Drive (*Open with > Google Colaboratory*), choose a GPU runtime (T4 is enough, L4 is faster) and run all cells.
   The large files (index and adapter weights) are downloaded from the GitHub Release on first use.
3. Suggested order to reproduce the results: 3, 7, 8 (the other notebooks only check the frozen files in frozen mode).

### On your own machine

```bash
git clone https://github.com/Sharankaranam/MSGAI-HS2026
cd MSGAI-HS2026/citeright
pip install -r requirements.txt
jupyter lab notebooks/
```
A CUDA GPU with at least 16 GB is needed for the Qwen steps (4-bit loading uses `bitsandbytes`, Linux / WSL recommended).
The notebooks find the repository from `notebooks/` or `data_prep/` automatically.

### Starting from scratch

Run `data_prep/00a-00c` on the unarXive 2022 open subset (`unarXive_230324_open_subset.tar.xz`, about 4.8 GB, download it from its
official page), then the notebooks 1 to 8 with `MODE = "full"`, **in an empty copy of the repository** (full mode overwrites the
frozen files). Expected differences with our results:

- **Human labels**: new answers give new sentences, so our 117 labels no longer apply. Notebook 6 samples new sentences
  (`CREATE_SHEET = True` creates a labelling sheet); label them and export them to `data/human_labels/human_labels.csv`.
  **Our labels are only valid with our frozen answers** (`data/answers/answers_V2.json`, `answers_V2b.json`, `answers_V2_extra.json`):
  keep these files if you want to reuse them.
- The evaluation set will have the same size and kind but other questions (the sampling settings of the first run were not saved).
- `data/verifier/raw/synthetic_raw.jsonl` (34 passages with question/answer pairs) comes from a first version of notebook 4
  (Gemini teacher) that was not kept; without it the training data is slightly different.
- LLM generation is not bit-exact across GPUs and library versions.

## Data and provenance

- `MANIFEST.json` lists every file copied from the original project with its MD5. All 8 notebooks reproduce the original numbers
  from these files (`CHECK = True` prints `OK`).
- **Human labels**: 129 cited sentences (V2: 22, V2b: 16, V2_extra: 91 — extra QASPER test questions answered by the same V2 system),
  labelled by one team member (Kenny): 87 *Supported*, 30 *Not supported*, 12 *Unsure*, so **117 usable**. The planned second label
  was not done independently (the `label_2` column repeats `label`), so no inter-annotator agreement is reported.
  The sample was drawn at random, without any verifier score. Guidelines: notebook 6, section 4.
- **Verifier training data**: built from unarXive passages, never from QASPER papers (they are the test papers), split by paper.
  The teacher was Qwen2.5-7B-Instruct (4-bit, local), not Gemini (the API kept failing).
- **Verifier versions**: v1 was trained on synthetic data only and scored below zero-shot on SciFact dev (0.679 vs 0.803):
  it had learned the style of the synthetic data. v2 adds 434 SciFact *train* pairs (no abstract shared with SciFact dev).
  For v2, SciFact dev is therefore in-domain; the human labels stay out-of-domain. The v1 training code was overwritten by v2 in
  the first project; `notebooks/5_train_verifier` reconstructs it, the adapter in the Release is the original one.

## Corrections made while preparing this repository

**Citation written after the full stop.** Qwen often writes the citation after the sentence (`... a dataset of 29,794 articles. [2]`),
as its prompt asks ("after each claim, cite the passage"). The first version split answers at every full stop, so `[2]` became a
separate piece and the real sentence looked uncited. For V2 this concerned 41 of 79 sentences. Consequences in the first version:
- the citation metrics were too low (V2: 72% of sentences "without citation", citation recall 0.08 instead of 0.30);
- in the end-to-end system, even the *none* filter turned such an answer into `[2]` (answer F1 0.051 instead of 0.241), and the
  verifiers were given empty claims.

`split_sentences()` in `verifier_common.py` now attaches a citation-only piece to the sentence before it. The first results are kept
for traceability (`results/rag/summary.json`, `results/end_to_end/end_to_end.json`, `speed.json`); the corrected ones are the
`*_corrected` files. The human-labelled sentences were sampled with the first splitting: the labelled set only contains sentences
whose citation is inside the sentence. The F1 and abstention numbers do not depend on the splitting.

## Limitations

- 100 evaluation questions and 117 human labels (one labeller): differences of a few points are within noise (see the intervals).
- Qwen2.5-7B was both the teacher of the synthetic data and a benchmarked judge: its synthetic-test score is optimistic.
- The NLI citation metrics use the same model as the NLI baseline filter.
- Answer F1 is low for every system: QASPER answers are short and free-form, and the prompt asks for one or two sentences.

## External data and models: where they come from and how to get them

Nothing below was created by us. Each resource keeps its own license; this repository only distributes files we derived from them
(passages, answers, labels, scores).

| Resource | Used for | How it is obtained | Link |
|---|---|---|---|
| **unarXive 2022, open subset** (`unarXive_230324_open_subset.tar.xz`, 4.8 GB) | the corpus of cs.CL / cs.LG papers (passages of the index, verifier training data) | **by hand**: download the archive from Zenodo, put it in `Downloads/` or `data/corpus/`, run `data_prep/` | [Zenodo record 7752615](https://zenodo.org/records/7752615) · [paper](https://arxiv.org/abs/2303.14957) · [code](https://github.com/IllDepence/unarXive) |
| **QASPER v0.3** (train / dev / test, CC BY 4.0) | evaluation questions (dev), extra questions for the human labels (test), list of papers excluded from training | automatic (notebooks 3 and 6, only in full mode) | [allenai.org/data/qasper](https://allenai.org/data/qasper) · [paper](https://arxiv.org/abs/2105.03011) |
| **SciFact** | verifier test (dev, 300 claims) and v2 training data (train) | automatic (notebooks 5 and 7) | [github.com/allenai/scifact](https://github.com/allenai/scifact) · [data.tar.gz](https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz) |
| **LLM-AggreFact** (optional, gated, CC BY-ND 4.0, evaluation only) | general-domain verifier test | accept the terms on Hugging Face, add `HF_TOKEN` to Colab Secrets, set `RUN_AGGREFACT = True` in notebook 7 | [huggingface.co/datasets/lytang/LLM-AggreFact](https://huggingface.co/datasets/lytang/LLM-AggreFact) |
| **Qwen2.5-3B-Instruct** | answer generator and base of the verifier | automatic (Hugging Face) | [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) |
| **Qwen2.5-7B-Instruct** | teacher of the verifier data (notebook 4) and benchmark judge (notebook 7) | automatic (15 GB) | [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) |
| **bge-small-en-v1.5** | passage and question embeddings | automatic | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) |
| **NLI DeBERTa-v3-base** | citation metric judge and baseline verifier | automatic | [cross-encoder/nli-deberta-v3-base](https://huggingface.co/cross-encoder/nli-deberta-v3-base) |
| **DeBERTa-v3-base MNLI-FEVER-ANLI** | filter of the verifier training data (a different model from the judge) | automatic | [MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) |
| **MiniCheck Flan-T5-Large** | baseline verifier | automatic | [lytang/MiniCheck-Flan-T5-Large](https://huggingface.co/lytang/MiniCheck-Flan-T5-Large) · [paper](https://arxiv.org/abs/2404.10774) |
| Gemini API (planned, not used in the final data) | first teacher of the verifier data | optional (`TEACHER_BACKEND`, needs `GEMINI_API_KEY`) | – |

*Made by the team*: the human labels (Google Sheet "CiteRight - human labels", exported to `data/human_labels/human_labels.csv`),
all code, and every file in `data/` and `results/` derived from the resources above.

