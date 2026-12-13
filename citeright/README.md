# CiteRight — checking the citations of a scientific RAG system

CiteRight answers questions about scientific papers with a small open model (Qwen2.5-3B-Instruct), cites the passages it used,
and then **checks every cited sentence** with a citation verifier (Qwen2.5-3B + LoRA). Sentences whose cited passage does not
support them are removed; if nothing is left, the system answers *"Not enough evidence."*

Project of the CiteRight team, course MSGAI (HS 2026). The project lives in the `citeright/` folder of the
[MSGAI-HS2026](https://github.com/Sharankaranam/MSGAI-HS2026) repository; all paths below are relative to this folder.

```mermaid
flowchart LR
    Q(["Question"]) --> R["Retrieval<br/>bge-small-en-v1.5<br/>4 passages of at most 180 words"]
    R --> G["Generation<br/>Qwen2.5-3B-Instruct<br/>answer with [n] citations"]
    G --> S["Sentence splitting<br/>split_sentences()"]
    S --> V{"Verifier on each cited sentence<br/>Qwen2.5-3B + LoRA v2, 4-bit<br/>P(supported) >= 0.675 ?"}
    V -- "yes" --> K["sentence kept"]
    V -- "no, or no citation" --> D["sentence removed"]
    K --> F(["Filtered answer<br/>'Not enough evidence.' if nothing is kept"])
    D --> F
```

**Contents:** [What is original](#what-is-original) · [How to run](#how-to-run) ·
[Model adaptation and inference optimization](#model-adaptation-and-inference-optimization) · [Evaluation](#evaluation) ·
[Reproduce each result](#reproduce-each-result) · [Repository](#repository) · [Data and provenance](#data-and-provenance) ·
[Limitations](#limitations) · [External data and models](#external-data-and-models)

## What we contribute

A RAG system that cites its sources looks trustworthy even when the cited passage does not say what the answer claims, and
small models often make this mistake. Checking citations with a separate model is not new (see below). Our work applies this
idea to a small RAG system on scientific papers, builds the verifier for this task, and measures what it changes for the
final answers.

- **A system that checks its own citations.** Qwen2.5-3B-Instruct answers questions about a paper from passages retrieved
  with bge-small-en-v1.5 and cites them. The same model, fine-tuned with LoRA, then judges each cited sentence against the
  passage it cites. Unsupported sentences are removed, and if none is left the system answers *"Not enough evidence."*
  The verifier reads a single *Yes* / *No* token on a 4-bit base, so both models run together on one small GPU.
- **Training data designed for citation errors.** Teacher models (Gemini, then Qwen2.5-7B-Instruct) turned passages of
  computer-science papers into supported and unsupported claims. The unsupported ones reproduce the typical error of a RAG
  system: a passage of the same paper that is close to the topic but does not state the claim, or a claim with one detail
  changed. Answers of our own generator, judged by the teacher, and expert-written SciFact claims complete the data.
- **An evaluation on our own system.** Besides public benchmarks, the verifiers are tested on cited sentences of our own
  answers, labelled by hand by two team members, and the filter is evaluated on the complete system: abstention, quality
  of the kept citations, and cost.
- **What we learned.** A verifier trained only on synthetic data looked perfect on its own test set but failed on real
  scientific claims; a small amount of human-written data was needed. Details of the pipeline, such as where the model
  writes its citation, changed the measured citation quality more than the choice of model.
- **A usable application.** The [demo](demo/README.md) runs the same pipeline on an uploaded PDF, or checks the citations of
  any text, and shows the verifier's decision for every sentence.

The closest prior work is [MiniCheck](https://arxiv.org/abs/2404.10774), a small general-purpose fact-checker trained on
synthetic data, which we use as a baseline. CiteRight instead targets the citations of a RAG system on scientific papers:
the verifier is built from the generator's own base model, tested on the generator's own sentences, and evaluated by its
effect on the final answers.

## How to run

The repository contains every intermediate file of the project (answers, training data, labels, scores), so the notebooks can
be run **without retraining or regenerating anything**. This is the default (`MODE = "frozen"`). The only exception is
notebook 2, a quick test that always runs Qwen on 3 questions.

### On Google Colab

1. Copy the project into Google Drive, at the path the notebooks expect (`MyDrive/citeright_repo`), by running in a Colab cell:
   ```python
   from google.colab import drive; drive.mount("/content/drive")
   !git clone --depth 1 https://github.com/Sharankaranam/MSGAI-HS2026 /content/MSGAI-HS2026
   !cp -r /content/MSGAI-HS2026/citeright /content/drive/MyDrive/citeright_repo
   ```
2. Open a notebook of `notebooks/` from Drive (*Open with > Google Colaboratory*), choose a GPU runtime (T4 is enough) and
   run all cells. The notebooks install the packages that Colab does not provide (`peft`, `bitsandbytes`); the large files
   (index and adapter weights) are downloaded from the GitHub Release on first use.

### On your own machine

```bash
git clone https://github.com/Sharankaranam/MSGAI-HS2026
cd MSGAI-HS2026/citeright
pip install -r requirements.txt
jupyter lab notebooks/
```
A CUDA GPU with at least 16 GB is needed for the Qwen steps (4-bit loading uses `bitsandbytes`, Linux / WSL recommended).
The notebooks find the repository from `notebooks/` automatically.

### Settings

Every notebook of `notebooks/` starts with two settings:

- `MODE = "frozen"` (default): a step whose output file exists is **loaded, not recomputed**; only missing outputs are computed.
- `CHECK = True`: the cheap steps are recomputed into `results/_check/` and compared with the frozen files (`OK` / `DIFF`);
  the frozen files are never overwritten.

In frozen mode the notebooks can be run in any order: every file they read is already in the repository. Notebooks 3, 7 and 8
produce the main results.

`MODE = "full"` recomputes everything from the unarXive archive (`data_prep/` first, then notebooks 1 to 8). It must be run in
an empty copy of the repository, because it overwrites the frozen files. The new answers give new cited sentences, so the human
labels of `data/human_labels/` no longer apply and a new labelling round is needed (notebook 6). LLM generation is not
bit-exact across GPUs and library versions.

### Demo

An interactive demo of the system (Gradio) is in `demo/`: see [`demo/README.md`](demo/README.md).

## Model adaptation and inference optimization

### Adaptation: from a chat model to a citation verifier

Qwen2.5-3B-Instruct is fine-tuned with QLoRA (notebook 5) to answer one question: does this passage support this claim,
*Yes* or *No*?

| | |
|---|---|
| Method | LoRA on a 4-bit (NF4) base: r = 16, alpha = 32, dropout 0.05, on all attention and MLP projections |
| Training data | 900 synthetic pairs written with teacher models (notebook 4) + 434 SciFact *train* pairs (notebook 5) |
| Kinds of synthetic pairs | correct claims, hard negatives (the most similar other passage of the same paper), perturbed claims, answers of Qwen itself judged by the teacher |
| Objective | class-weighted cross-entropy on the *Yes* / *No* tokens only, so training matches the one-token scoring used at inference |
| Validation | 118 synthetic pairs + 150 SciFact *train* pairs kept apart; used to choose the checkpoint and the decision threshold (0.675), never the test sets |
| Cost of the final version (v2) | 50 minutes on a Tesla T4, 5.8 GB peak GPU memory |

**Effect of the adaptation** (balanced accuracy, untrained Qwen2.5-3B *zero-shot* vs the final verifier, LoRA v2 on a 4-bit base):

| Test data | Zero-shot | LoRA v2, 4-bit |
|---|---|---|
| Human labels (117 cited sentences of our system) | 0.825 | 0.843 |
| SciFact dev (300 claim-abstract pairs) | 0.803 | 0.878 |

On the human labels the difference is within noise. A first version (v1), trained on synthetic data only, scored *below*
zero-shot on SciFact dev (0.679): it had learned the style of the synthetic data. Adding SciFact *train* pairs (v2) fixed
this, but SciFact dev is therefore in-domain for v2; the human labels are the out-of-domain test.

### Inference: what makes the verifier cheap, and what does not

LoRA v2 on the 93 cited sentences of the V2 and V2b answers to the 100 evaluation questions, NVIDIA L4, one sentence at a
time unless stated (notebook 8, `results/end_to_end/speed_corrected.json`):

| Setup | ms / sentence | Peak GPU memory | Result |
|---|---|---|---|
| fp16, the label is generated (reference) | 207 | 7.2 GB | |
| fp16, one-token scoring | 108 | 7.4 GB | faster: the decision is read from a single forward pass |
| fp16, one-token scoring, batches of 8 | 124 | 9.7 GB | no gain |
| **4-bit, one-token scoring (final verifier)** | 167 | **3.3 GB** | less than half the memory; same decision as fp16 for 97.8% of the sentences |
| 4-bit, one-token scoring + KV-cache prefix reuse | 303 | 3.2 GB | slower: the 93 sentences cite 80 different passages, so there is little to reuse |

One-token scoring is the speed gain. The 4-bit base is a memory gain: it is slower than fp16, but the verifier then fits next
to the generator on a small GPU. KV-cache reuse would need many sentences that cite the same passage.

## Evaluation

| Dataset | Size | What it tests | Labels |
|---|---|---|---|
| QASPER dev | 100 questions (30 unanswerable) | quality and abstention of the complete system | QASPER annotators |
| Human-labelled citations | 117 cited sentences | the verifier on the sentences of our own system | our team |
| SciFact dev | 300 claim-abstract pairs | the verifier on expert-written scientific claims | experts |
| Synthetic test | 106 pairs, papers never seen in training | the verifier on the kind of data it was trained on | teacher models |

We compare **8 verifier setups**, **4 RAG variants** and **6 filter settings** on the complete system. Verifiers are compared on balanced accuracy, macro F1,
AUROC, precision and recall on unsupported claims, speed and GPU memory. All numbers are in `results/`.

**RAG answers on 100 QASPER questions** (70 answerable, 30 unanswerable) — notebook 3, `results/rag/summary_corrected.json`.
Answer F1 is computed on the 70 answerable questions (an abstention scores 0). *Abstains wrongly*: share of answerable
questions answered "Not enough evidence". *Citation precision (NLI)*: share of citations whose passage alone entails the cited
sentence, according to the NLI judge.

| System | Answer F1 | Abstains on unanswerable | Abstains wrongly | Citation precision (NLI) |
|---|---|---|---|---|
| V1: no evidence | 0.131 | 0% | 0% | – |
| V2: 4 retrieved passages | 0.241 | 63% | 31% | 0.37 |
| V2k8: 8 retrieved passages | 0.248 | 67% | 24% | 0.42 |
| V2b: whole paper (≤ 6,000 words) | 0.319 | 67% | 16% | 0.22 |

V2 is the system used for the human labels, the end-to-end system and the demo.

**Citation verifiers on three datasets** — notebook 7, `results/benchmarks/verifier_benchmark_all.csv`
(intervals: `qasper_human_details.json`). Of the 129 human-labelled sentences, the 12 *Unsure* are left out.
Balanced accuracy at a threshold fixed beforehand (0.5, or the validation threshold for the LoRA verifiers), with a 95%
bootstrap interval on the human labels.

| Verifier | Human labels (117) | SciFact dev (300) | Synthetic test (106) |
|---|---|---|---|
| NLI DeBERTa | 0.664 [0.57, 0.75] | 0.542 | 0.878 |
| MiniCheck (Flan-T5-Large) | 0.821 [0.74, 0.91] | 0.806 | 0.956 |
| Qwen2.5-3B zero-shot | 0.825 [0.74, 0.90] | 0.803 | 0.938 |
| Qwen2.5-3B + LoRA v1 (synthetic data) | 0.814 [0.72, 0.90] | 0.679 | 0.969 |
| Qwen2.5-3B + LoRA v2, fp16 | 0.837 [0.75, 0.91] | 0.896 | 0.989 |
| **Qwen2.5-3B + LoRA v2, 4-bit (final verifier)** | **0.843 [0.75, 0.92]** | 0.878 | **0.992** |
| Qwen2.5-7B-Instruct judge (4-bit) | 0.844 [0.75, 0.92] | 0.849 | 0.973 |

With 117 items the intervals overlap: the LLM-based verifiers are not statistically different on these data; NLI is clearly
worse. LoRA v2 was trained partly on SciFact train, so its SciFact dev score is in-domain (see *Data and provenance*).
The eighth setup (LoRA v1, 4-bit), the other metrics, speed and GPU memory are in the CSV file.

**End-to-end system, V2 answers** — notebook 8, `results/end_to_end/end_to_end_corrected.csv`

| Filter | Answer F1 | Abstains on unanswerable | Abstains wrongly | Citation precision (NLI) | Citation precision (human) |
|---|---|---|---|---|---|
| none (answers as generated) | 0.241 | 63% | 31% | 0.37 | 0.72 (n=18) |
| uncited sentences removed | 0.212 | 63% | 33% | 0.37 | 0.72 (n=18) |
| + NLI DeBERTa | 0.104 | 83% | 69% | 0.86 | 0.89 (n=9) |
| + MiniCheck | 0.186 | 80% | 49% | 0.48 | 0.92 (n=13) |
| + Qwen zero-shot | 0.179 | 83% | 54% | 0.51 | 0.89 (n=9) |
| **+ LoRA v2 verifier (final)** | 0.178 | **83%** | 53% | **0.59** | **0.92 (n=13)** |

The verifier makes the system abstain more on unanswerable questions and keeps more reliable citations, at the cost of more
wrong abstentions and a lower answer F1. The NLI metric favours the NLI filter (same model as the judge); the human numbers
rest on few sentences (n = kept sentences with a human label).

## Reproduce each result

With the default settings (`MODE = "frozen"`), from the files of this repository:

| Result | Notebook | Output file |
|---|---|---|
| RAG answers (V1, V2, V2k8, V2b) | `3_rag_eval` | `results/rag/summary_corrected.json` |
| LoRA training curves and thresholds | `5_train_verifier` | `results/verifier/verifier_training_v1.json`, `verifier_training_v2.json` |
| Human label statistics | `6_human_labels` | `results/human_labels_stats.json` |
| Verifier benchmark | `7_benchmarks` | `results/benchmarks/verifier_benchmark_all.csv`, `.png` |
| End-to-end filters | `8_end_to_end` | `results/end_to_end/end_to_end_corrected.csv` |
| Speed and memory | `8_end_to_end` | `results/end_to_end/speed_corrected.json` |

## Repository

```
citeright/
├── README.md
├── config.py               paths, MODE / CHECK settings, download of the large files from the Release
├── verifier_common.py      verifier prompt, sentence splitting, metrics (imported by notebooks 1-8 and the demo)
├── requirements.txt
├── MANIFEST.json           size and MD5 of the main frozen files
├── data_prep/              00a-00c: unarXive archive -> cleaned cs.CL / cs.LG corpus (CPU, run once)
├── notebooks/              1-8: the project, in order, with their outputs
├── demo/                   app.py (Gradio), demo_colab.ipynb, README.md
├── archive/                two early notebooks, kept for provenance (not needed to run the project)
├── data/
│   ├── corpus/             description of the corpus only (the corpus itself is rebuilt by data_prep/)
│   ├── index/              passages and embeddings (GitHub Release)
│   ├── eval/               the 100 QASPER questions, their papers, the list of all QASPER papers
│   ├── answers/            frozen RAG answers (V1, V2, V2k8, V2b, V2_extra)
│   ├── verifier/           verifier training data (train / val / test) and the raw teacher outputs
│   ├── human_labels/       129 labelled cited sentences (117 usable, 12 Unsure)
│   └── benchmarks/         benchmark files: human labels, SciFact dev, synthetic test
├── results/
│   ├── rag/                notebook 3
│   ├── verifier/           notebooks 4 and 5
│   ├── benchmarks/         notebook 7
│   ├── end_to_end/         notebook 8
│   └── human_labels_stats.json   notebook 6
└── models/
    ├── verifier_lora_v1/   adapter config and threshold (weights in the GitHub Release)
    └── verifier_lora_v2/   final verifier: adapter config and threshold (weights in the GitHub Release)
```

How the files flow between the notebooks (external sources in grey):

```mermaid
flowchart LR
    subgraph EXT["External sources"]
        U[("unarXive 2022<br/>open subset")]
        Q[("QASPER v0.3")]
        SF[("SciFact")]
        T[("Teachers<br/>Gemini, Qwen2.5-7B")]
        K[("Labelling sheet")]
        AG[("LLM-AggreFact<br/>optional, not run")]
    end
    subgraph PREP["Corpus and index"]
        P["data_prep 00a-00c"] --> C["data/corpus"] --> N1["1 index"] --> I["data/index"]
    end
    subgraph RAGEVAL["RAG evaluation"]
        N3["3 RAG evaluation"] --> E["data/eval"]
        N3 --> A["data/answers"]
    end
    subgraph VER["Verifier"]
        N4["4 verifier data"] --> VD["data/verifier"] --> N5["5 LoRA training"] --> M["models/verifier_lora_v1, v2"]
    end
    subgraph TEST["Tests of the verifier"]
        N6["6 human labels"] --> H["data/human_labels"]
        N7["7 benchmarks"]
        N8["8 end-to-end"]
    end
    U --> P
    Q --> N3
    Q --> N6
    I --> N2["2 quick test"]
    I --> N4
    E --> N4
    T --> N4
    SF --> N5
    SF --> N7
    A --> N6
    K --> H
    H --> N7
    M --> N7
    AG -.-> N7
    A --> N8
    H --> N8
    M --> N8
    I --> DEMO["demo"]
    M --> DEMO
    classDef ext fill:#eee,stroke:#999,color:#333
    class U,Q,SF,T,K,AG ext
```

| Notebook | What it does | Main outputs | GPU |
|---|---|---|---|
| `data_prep/00a-00c` | extract the cs.CL / cs.LG papers of unarXive, number their paragraphs, put formulas / citations back into the text | `data/corpus/` | no |
| `1_build_index` | 3,000 random papers -> 173,223 passages (2,954 papers have passages) -> bge-small embeddings | `data/index/` | only in full mode |
| `2_baselines` | quick test: V1 vs V2 on 3 questions; saves nothing | – | yes |
| `3_rag_eval` | QASPER evaluation set, answers V1 / V2 / V2k8 / V2b, metrics | `data/eval/`, `data/answers/`, `results/rag/` | recommended (NLI judge); yes in full mode |
| `4_verifier_data` | verifier training data (teachers: Gemini, then Qwen2.5-7B) | `data/verifier/`, `results/verifier/` | only in full mode |
| `5_train_verifier` | LoRA v1 and v2, threshold chosen on validation | `models/`, `results/verifier/` | yes |
| `6_human_labels` | cited sentences to label, label statistics | `data/human_labels/`, `results/human_labels_stats.json` | only in full mode |
| `7_benchmarks` | 8 verifiers on human labels, SciFact dev and the synthetic test (+ LLM-AggreFact, optional) | `data/benchmarks/`, `results/benchmarks/` | yes |
| `8_end_to_end` | RAG + verifier filter, speed measurements | `results/end_to_end/` | yes |

## Data and provenance

- **Frozen files**: `MANIFEST.json` gives the size and MD5 of the main frozen files (evaluation set, answers, verifier data,
  human labels, index, adapters, first results), to check that they are unchanged. In the saved outputs, the frozen-mode
  checks of notebooks 1 and 3 to 8 print `OK`; notebook 2 is a quick test and saves nothing.
- **Evaluation set**: sampled by `archive/4_eval_generate.ipynb` (seed 0, all 281 QASPER dev papers). Running its sampling code
  again gives exactly the 100 questions of `data/eval/eval_set.json`.
- **Human labels**: 129 cited sentences were labelled, 128 by Kenny and 1 by Sharan (V2: 22, V2b: 16, V2_extra: 91 — V2_extra are 400 extra
  questions of the QASPER test split answered by the same V2 system): 87 *Supported*, 30 *Not supported*, 12 *Unsure*. The 12
  *Unsure* sentences are left out, so the benchmarks use **117 labels** (the first labels). Sharan also labelled
  Kenny's 128 sentences independently (`label_2`). The two labels are identical on 124 of 128 sentences (Cohen's kappa 0.94); the
  4 differences are sentences that the second labeller marked *Unsure*. On the 112 sentences that neither marked *Unsure*, they
  always agree (kappa 1.00, `results/human_labels_stats.json`). No verifier score was used to choose the
  sentences. Guidelines: notebook 6, section 4.
- **Verifier training data**: built from unarXive passages, never from QASPER papers (they are the test papers), split by paper
  (80 / 10 / 10). Two teachers were used. The question/answer pairs come from Gemini for the first runs
  (`synthetic_raw.jsonl` and the first records of `verifier_qa_raw.jsonl`), then from Qwen2.5-7B-Instruct (4-bit, local) when
  the Gemini API kept failing; the perturbed claims and the judgements of Qwen's answers were all made by Qwen2.5-7B.
- **Verifier versions**: v1 was trained on the synthetic data only and scored below zero-shot on SciFact dev (0.679 vs 0.803).
  v2 adds 434 SciFact *train* pairs (no abstract shared with SciFact dev), so for v2 SciFact dev is in-domain; the human labels
  stay out-of-domain.
- **Corrections**: the first version of `split_sentences()` cut an answer at every full stop, so a citation written after it
  (`... articles. [2]`) became a separate piece and its sentence looked uncited. The corrected splitting gives the `*_corrected`
  results (used in *Evaluation*); the first results are kept (`results/rag/summary.json`, `results/end_to_end/end_to_end.json`, `speed.json`). The
  human-labelled sentences (notebook 6) and the verifier training data (notebook 4, `LEGACY_SPLIT = True`) were built with the
  first splitting and are kept as they are.

## Limitations

- 100 evaluation questions and 117 human labels: differences of a few points are within noise (see the intervals).
- Qwen2.5-7B was one of the teachers of the synthetic data and is also a benchmarked judge: its synthetic-test score is optimistic.
- The NLI citation metrics use the same model as the NLI baseline filter.
- Answer F1 is low for every system: QASPER answers are short and free-form, and the prompt asks for one or two sentences.

## External data and models

None of the resources below was created by the team. Each keeps its own license; this repository only distributes files derived
from them (passages, answers, labels, scores).

| Resource | Used for | How it is obtained | Link |
|---|---|---|---|
| **unarXive 2022, open subset** (`unarXive_230324_open_subset.tar.xz`, 4.8 GB) | the corpus of cs.CL / cs.LG papers (passages of the index, verifier training data) | **by hand**: download the archive from Zenodo, put it in `Downloads/` or `data/corpus/`, run `data_prep/` | [Zenodo record 7752615](https://zenodo.org/records/7752615) · [paper](https://arxiv.org/abs/2303.14957) · [code](https://github.com/IllDepence/unarXive) |
| **QASPER v0.3** (train / dev / test, CC BY 4.0) | evaluation questions (dev), extra questions for the human labels (test), list of papers excluded from training | automatic (notebooks 3 and 6, only in full mode) | [allenai.org/data/qasper](https://allenai.org/data/qasper) · [paper](https://arxiv.org/abs/2105.03011) |
| **SciFact** | verifier test (dev) and v2 training data (train) | automatic (notebooks 5 and 7) | [github.com/allenai/scifact](https://github.com/allenai/scifact) · [data.tar.gz](https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz) |
| **LLM-AggreFact** (optional, gated, CC BY-ND 4.0, evaluation only; not run) | general-domain verifier test | accept the terms on Hugging Face, add `HF_TOKEN` to Colab Secrets, set `RUN_AGGREFACT = True` in notebook 7 | [huggingface.co/datasets/lytang/LLM-AggreFact](https://huggingface.co/datasets/lytang/LLM-AggreFact) |
| **Qwen2.5-3B-Instruct** | answer generator and base of the verifier | automatic (Hugging Face) | [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) |
| **Qwen2.5-7B-Instruct** | one of the teachers of the verifier data (notebook 4) and benchmark judge (notebook 7) | automatic (15 GB) | [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) |
| **Gemini API** | first teacher of the verifier data (part of the question/answer pairs) | optional in notebook 4 (`TEACHER_BACKEND`, needs `GEMINI_API_KEY`) | – |
| **bge-small-en-v1.5** | passage and question embeddings | automatic | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) |
| **NLI DeBERTa-v3-base** | citation metric judge and baseline verifier | automatic | [cross-encoder/nli-deberta-v3-base](https://huggingface.co/cross-encoder/nli-deberta-v3-base) |
| **DeBERTa-v3-base MNLI-FEVER-ANLI** | filter of the verifier training data (a different model from the judge) | automatic | [MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) |
| **MiniCheck Flan-T5-Large** | baseline verifier | automatic | [lytang/MiniCheck-Flan-T5-Large](https://huggingface.co/lytang/MiniCheck-Flan-T5-Large) · [paper](https://arxiv.org/abs/2404.10774) |

*Made by the team*: the human labels (Google Sheet "CiteRight - human labels", exported to `data/human_labels/human_labels.csv`),
all code, and every file in `data/` and `results/` derived from the resources above.
