"""CiteRight - code shared by the notebooks.

Every notebook imports this file, so the verifier prompt, the label tokens, the sentence
splitting and the metrics are IDENTICAL in training, benchmarks and the end-to-end system.
Paths and run settings are in config.py.

Change compared with the first version of the project (see README, "Corrections"):
split_sentences() now attaches a citation written AFTER the full stop ("... articles. [2]")
to the sentence before it. The old behaviour made "[2]" a sentence of its own, so the real
sentence looked uncited. split_sentences(answer, legacy=True) keeps the old behaviour, only
to reproduce the first results.
"""

import json
import os
import re
import time

import numpy as np

from config import *  # noqa: F401,F403  (paths, model names, MODE / CHECK helpers)

# ---------------------------------------------------------------------------
# 1. The verifier input/output contract (unchanged: the trained adapters depend on it)
# ---------------------------------------------------------------------------
# The passage comes BEFORE the claim. Claims of one answer that cite the same passage
# then share the same prefix, which is what KV-cache prefix reuse (notebook 8) needs.
VERIFIER_SYSTEM = (
    "You check citations in answers about scientific papers. "
    "You get a passage and a claim. Reply Yes if the passage supports the claim, "
    "and No if it does not (the claim is wrong, not mentioned, or goes beyond the passage). "
    "Reply with one word: Yes or No."
)
CLAIM_MARKER = "\n\nClaim:"
MAX_PASSAGE_WORDS = 700   # long passages (LLM-AggreFact documents) are cut to keep prompts short

YES_WORD = "Yes"
NO_WORD = "No"


def cut_words(text, limit=MAX_PASSAGE_WORDS):
    words = text.split()
    if len(words) <= limit:
        return text
    return " ".join(words[:limit]) + " ..."


def build_verifier_messages(claim, passage):
    user_text = "Passage:\n" + cut_words(passage) + CLAIM_MARKER + " " + claim.strip() + "\n\nIs the claim supported by the passage?"
    return [{"role": "system", "content": VERIFIER_SYSTEM},
            {"role": "user", "content": user_text}]


def verifier_prompt_text(tokenizer, claim, passage):
    messages = build_verifier_messages(claim, passage)
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def label_token_ids(tokenizer):
    # The answer is ONE token. We check that "Yes" and "No" are single, different tokens.
    yes_ids = tokenizer.encode(YES_WORD, add_special_tokens=False)
    no_ids = tokenizer.encode(NO_WORD, add_special_tokens=False)
    if len(yes_ids) != 1 or len(no_ids) != 1 or yes_ids[0] == no_ids[0]:
        raise ValueError("Yes/No are not single distinct tokens: " + str(yes_ids) + " " + str(no_ids))
    return yes_ids[0], no_ids[0]


def load_qwen(tokenizer_only=False, four_bit=False, adapter=None, device="cuda"):
    """Qwen2.5-3B-Instruct (local copy if there is one), optionally 4-bit and/or with a LoRA adapter."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    source = qwen_source()
    tokenizer = AutoTokenizer.from_pretrained(source)
    tokenizer.padding_side = "left"          # left padding: the last position is the answer position
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer_only:
        return tokenizer, None
    if four_bit:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(source, quantization_config=bnb, device_map=device)
    else:
        model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=torch.float16, device_map=device)
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    return tokenizer, model


def qwen_support_probs(tokenizer, model, claims, passages, batch_size=8):
    # One-token scoring: ONE forward pass per batch, no generation.
    # P(Supported) = softmax over the two logits [Yes, No] at the answer position.
    import torch
    yes_id, no_id = label_token_ids(tokenizer)
    probs = []
    for start in range(0, len(claims), batch_size):
        texts = []
        for claim, passage in zip(claims[start:start + batch_size], passages[start:start + batch_size]):
            texts.append(verifier_prompt_text(tokenizer, claim, passage))
        inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            logits = model(**inputs).logits[:, -1, :]
        two = torch.stack([logits[:, yes_id], logits[:, no_id]], dim=1).float()
        probs.extend(torch.softmax(two, dim=1)[:, 0].cpu().tolist())
    return probs


# ---------------------------------------------------------------------------
# 2. Answers -> sentences -> cited sentences
# ---------------------------------------------------------------------------
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_CITATIONS_ONLY = re.compile(r"^(\[\d+\][\s,;.]*)+$")   # "[2]", "[1][3].", "[1], [2]"


def is_abstention(answer):
    return "not enough evidence" in answer.lower()


def split_sentences(answer, legacy=False):
    """Split an answer into sentences.

    A piece made only of citations ("[2]") is attached to the sentence before it, because Qwen
    often writes the citation after the full stop: "... 29,794 articles. [2]".
    legacy=True gives the first version of the project (the citation stays a separate piece);
    it is only used to reproduce the first results.
    """
    parts = [s for s in _SENTENCE_END.split(answer.strip()) if s.strip() != ""]
    if legacy:
        return parts
    sentences = []
    for part in parts:
        if sentences and _CITATIONS_ONLY.match(part.strip()):
            sentences[-1] = sentences[-1] + " " + part.strip()
        else:
            sentences.append(part)
    return sentences


def strip_citations(sentence):
    return re.sub(r"\s*\[\d+\]", "", sentence).strip()


def cited_numbers(sentence, n_passages):
    numbers = []
    for text in re.findall(r"\[(\d+)\]", sentence):
        number = int(text)
        if 1 <= number <= n_passages and number not in numbers:
            numbers.append(number)
    return numbers


def cited_sentences(answer, passages, legacy=False):
    # The sentences we check: claim text, the cited passage numbers, and the cited text
    # (all cited passages joined, as for citation recall in notebook 3).
    items = []
    for position, sentence in enumerate(split_sentences(answer, legacy=legacy)):
        claim = strip_citations(sentence)
        if len(claim.split()) < 4:
            continue
        numbers = cited_numbers(sentence, len(passages))
        if len(numbers) == 0:
            continue
        cited_text = "\n\n".join(passages[n - 1] for n in numbers)
        items.append({"position": position, "sentence": sentence, "claim": claim,
                      "cited": numbers, "passage": cited_text})
    return items


# ---------------------------------------------------------------------------
# 3. RAG answer metrics (notebooks 3 and 8)
# ---------------------------------------------------------------------------
def normalize_answer(text):
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1(prediction, gold):
    # F1 between the words of the prediction and of the gold answer (as in SQuAD / QASPER)
    pred, gold = normalize_answer(prediction).split(), normalize_answer(gold).split()
    if not pred or not gold:
        return 0.0
    left, common = list(gold), 0
    for token in pred:
        if token in left:
            common += 1
            left.remove(token)
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(gold)
    return 2 * precision * recall / (precision + recall)


def answer_score(answer, gold_answers):
    # Best score over the annotators (their answers can differ); an abstention scores 0
    if is_abstention(answer):
        return 0.0
    best = 0.0
    for gold in gold_answers:
        if gold["kind"] == "unanswerable":
            continue
        if gold["kind"] == "yes_no":
            words = normalize_answer(answer).split()
            score = 1.0 if words and words[0] == gold["text"] else 0.0
        else:
            score = token_f1(answer, gold["text"])
        best = max(best, score)
    return best


def evidence_hit(passages, gold_evidence):
    # Did retrieval bring a gold evidence paragraph? (approximate: first 60 characters)
    keys = [k for k in (" ".join(e.split())[:60] for e in gold_evidence) if len(k) >= 30]
    if not keys:
        return None
    return int(any(key in passage for passage in passages for key in keys))


_NLI = {}


def _nli_judge():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    if not _NLI:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _NLI["tok"] = AutoTokenizer.from_pretrained(NLI_JUDGE)
        _NLI["model"] = AutoModelForSequenceClassification.from_pretrained(NLI_JUDGE).to(device).eval()
        _NLI["entail"] = [i for i, l in _NLI["model"].config.id2label.items() if l.lower() == "entailment"][0]
    return _NLI


def entails(premise, hypothesis):
    """NLI judge of the citation metrics: True if 'entailment' is the most likely label."""
    import torch
    judge = _nli_judge()
    inputs = judge["tok"](premise, hypothesis, return_tensors="pt", truncation=True, max_length=512).to(judge["model"].device)
    with torch.no_grad():
        return int(torch.argmax(judge["model"](**inputs).logits[0])) == judge["entail"]


def check_citations(answer, passages, legacy=False):
    """(sentences checked, supported, without citation, citations, good citations) for one answer.

    A sentence is checked if it has 4+ words without its citations. Recall: do all its cited passages
    together entail it? Precision: does each cited passage alone entail it?
    """
    n_sent = n_sup = n_nocit = n_cit = n_good = 0
    for sentence in split_sentences(answer, legacy=legacy):
        claim = re.sub(r"\[\d+\]", "", sentence).strip()   # same claim text as the first version
        if len(claim.split()) < 4:
            continue
        n_sent += 1
        numbers = cited_numbers(sentence, len(passages))
        if not numbers:
            n_nocit += 1
            continue
        if entails("".join(" " + passages[n - 1] for n in numbers), claim):
            n_sup += 1
        for n in numbers:
            n_cit += 1
            n_good += int(entails(passages[n - 1], claim))
    return n_sent, n_sup, n_nocit, n_cit, n_good


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


# ---------------------------------------------------------------------------
# 4. Verifier metrics
# ---------------------------------------------------------------------------
def verifier_metrics(labels, scores, threshold=0.5):
    # labels: 1 = supported, 0 = not supported. scores: P(supported).
    from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    labels = np.array(labels, dtype=int)
    scores = np.array(scores, dtype=float)
    preds = (scores >= threshold).astype(int)
    out = {
        "n": int(len(labels)),
        "share_supported": float(labels.mean()) if len(labels) else None,
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        # "unsupported" is the class we want to catch, so it is the positive class here
        "unsupported_precision": float(precision_score(1 - labels, 1 - preds, zero_division=0)),
        "unsupported_recall": float(recall_score(1 - labels, 1 - preds, zero_division=0)),
    }
    if len(set(labels.tolist())) == 2 and len(set(scores.tolist())) > 1:
        out["auroc"] = float(roc_auc_score(labels, scores))
    else:
        out["auroc"] = None
    return out


def best_threshold(labels, scores):
    # Threshold with the best balanced accuracy (chosen on VALIDATION data only)
    from sklearn.metrics import balanced_accuracy_score
    labels = np.array(labels, dtype=int)
    scores = np.array(scores, dtype=float)
    best_t, best_value = 0.5, -1
    for t in np.linspace(0.05, 0.95, 37):
        value = balanced_accuracy_score(labels, (scores >= t).astype(int))
        if value > best_value:
            best_t, best_value = float(t), value
    return best_t, float(best_value)


# ---------------------------------------------------------------------------
# 5. Small helpers
# ---------------------------------------------------------------------------
def read_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, value):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2)


def parse_json_list(text):
    # LLM replies sometimes wrap JSON in ```json fences
    text = text.strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("no JSON list in the answer")
    return json.loads(text[start:end + 1])
