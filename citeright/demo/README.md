# CiteRight demo

An interactive web page (Gradio) that runs the CiteRight system step by step: it retrieves passages, lets Qwen2.5-3B write
an answer with `[n]` citations, checks every cited sentence with our citation verifier, and removes the sentences that their
cited passage does not support.

| File | Content |
|---|---|
| `app.py` | the demo (Gradio app) |
| `demo_colab.ipynb` | starts `app.py` on Google Colab |
| `CiteRight_Demo.ipynb` | starts the demo with the new web page on Google Colab, in one click |
| `web_app.py` | the same demo with its own web page; it calls the functions of `app.py` |
| `web/`, `web_src/` | the web page (built) and its source code (React); open-source parts in `web/CREDITS.md` |

## New web page

The same four tabs and the same results as `app.py`, with a new interface: removed sentences are struck out in the answer
of Qwen, and a chart shows the score of each sentence next to the limit.

- **Google Colab**: open `demo/CiteRight_Demo.ipynb`, check that a T4 GPU is selected and choose *Runtime > Run all*. The last
  cell prints the link after about 1 minute and `READY` after about 3 minutes, when the models are loaded. The notebook
  contains its own copy of the page.
- **Your own machine**: `python demo/web_app.py` (same requirements and options as `app.py`).

The next sections describe `app.py`.

## How to start it

**Google Colab**

1. Open `demo/demo_colab.ipynb` in Colab (*File > Open notebook > GitHub*, paste the repository URL) and choose a GPU
   runtime (*Runtime > Change runtime type > T4 GPU* or better).
2. **Before running it, choose where the repository comes from**, in the first line of the first cell:
   - `USE_DRIVE = True`: the demo uses a copy of the project in Google Drive, at
     `MyDrive/citeright_repo`. Make this copy first, as in *How to run* of the main README.
   - `USE_DRIVE = False` (the value in the notebook): the first cell downloads the repository from GitHub; nothing has to be prepared.
3. Run the three cells: (1) get the repository, (2) install the packages, (3) start the demo.
4. The last cell prints a public link (`https://....gradio.live`): open it. Stop the cell to close the demo.

**Your own machine** (CUDA GPU with about 10 GB of memory, Linux or WSL for 4-bit loading):

```bash
git clone https://github.com/Sharankaranam/MSGAI-HS2026
cd MSGAI-HS2026/citeright
pip install -r requirements.txt
python demo/app.py            # then open http://127.0.0.1:7860
```

| Option | Effect |
|---|---|
| `--share` | also create a temporary public link (always on in Colab) |
| `--port 7861` | use another port |
| `--generator-4bit` | load the answer generator in 4-bit (less GPU memory; its answers can differ from the evaluated ones, which were generated in fp16) |

**Waiting times**: the first start takes a few minutes (Python packages; the retrieval index and the adapter weights are
downloaded from the GitHub Release; Qwen2.5-3B from Hugging Face). The page opens before the models are loaded, so the first
question takes longer: both Qwen models are loaded then. The next questions take a few seconds.

## The four tabs

### 1. Ask a question

Questions about the scientific papers of the project.

- **Example from the evaluation set**: one of our 100 QASPER evaluation questions. Choosing it selects the paper and shows
  the gold answers of the QASPER annotators and the answer our system gave during the evaluation. You can edit the question
  or ask your own question about the same paper.
- **Passages from**:
  - *This QASPER paper*: the 4 passages come from the selected paper. This is the system we evaluated.
  - *Whole unarXive index*: the 4 passages come from the 2,954 papers indexed in notebook 1. Not part of the evaluation.

Output: (1) the answer of Qwen before the verifier, (2) the answer after the verifier, (3) the decision and score for each
sentence, (4) the retrieved passages, with a link to the paper on arXiv and whether each passage supports a kept sentence.

### 2. Your own paper

The same system on your own document.

1. Upload a PDF, TXT or MD file (at most 50 pages). The demo reads it, cuts it into passages of about 180 words inside each
   page and prepares them once ("Ready: title · pages · passages").
2. Ask a question. The 4 passages come from your file, each shown with its page number.


### 3. Check an answer

The verifier alone, on any text: an answer written by you, by another chatbot or taken from a document.

- **Answer with [n] citations**: for example `The loaf is baked at 230 degrees Celsius [1]. The loaf bakes for 90 minutes [1].`
- **Numbered passages**: one passage per number, for example `[1] Bake the loaf at 230 degrees Celsius for 35 to 40 minutes. ...`
- **Question** (optional): used only for very short sentences such as `Yes [1].`, which are checked together with the question.

Each sentence is checked against the passage(s) it cites. Write the citation before the full stop (`... 230 degrees [1].`)
or at the very end of the answer: a citation placed between two sentences (`... degrees. [1] The loaf ...`) is read as the
start of the next sentence, which is how Qwen uses it (`[3] mentions that ...`).

### 4. Check one citation

One claim and one passage: P(supported) and the decision (Supported / Not supported).

## What happens inside

```
question
  -> retrieval: bge-small-en-v1.5 embeddings, cosine similarity, 4 best passages (passages of at most 180 words)
  -> generation: Qwen2.5-3B-Instruct (fp16), prompt of notebook 3, greedy decoding, at most 200 new tokens
  -> sentence splitting: verifier_common.split_sentences (a citation written after the full stop stays with its sentence)
  -> verifier: Qwen2.5-3B-Instruct 4-bit + LoRA v2 adapter, one forward pass and no generation,
               P(supported) = softmax over the "Yes" / "No" logits
  -> filter (notebook 8): a sentence without citation is removed; a cited sentence is kept if P(supported) >= 0.675
                          (threshold chosen on validation data, models/verifier_lora_v2/threshold.json);
                          if nothing is left, the answer becomes "Not enough evidence."
```

- The verifier gets the cited passage and the sentence without its `[n]` markers. If a sentence cites several passages,
  they are joined and checked together.
- If Qwen itself answers "Not enough evidence", the answer is kept as it is (decision "abstention").
- The demo imports `config.py` and `verifier_common.py` from the repository, so the prompt, the splitting and the threshold
  are the same as in the notebooks. It does not change any file of `data/` or `results/`; it only downloads the missing large
  files (index and adapter weights) from the GitHub Release.
- GPU memory: the generator (fp16, about 6-7 GB) and the verifier (4-bit, about 3-4 GB) are two separate copies of
  Qwen2.5-3B. Retrieval uses the GPU too when there is one.

## Decisions shown in the table

| Decision | Meaning |
|---|---|
| `kept` | the cited passage supports the sentence (P(supported) >= 0.675) |
| `removed: not supported` | the cited passage does not support the sentence (wrong detail, not mentioned, or wrong passage cited) |
| `removed: no citation` | the sentence cites no passage |
| `abstention (kept as is)` | the answer is "Not enough evidence" |

## Limitations

- The verifier judges meaning, not copying: a faithful paraphrase is supported, a changed number is not.
- It judges the cited passage only: a sentence that is true elsewhere in the paper but cites the wrong passage is removed.
- If the support is split between two passages that are not both cited, the sentence can be removed.

