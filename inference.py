# inference.py
"""
Updated inference script for intent + slot models saved in artifacts/.

Outputs JSON:
{
  "intent": "<intent_name>" or "fallback_to_human",
  "top_intents": [("<intent_name>", confidence), ...],
  "slots": {"PRODUCT": ["card"], "AMOUNT": ["20000"]},
  "confidence": 0.92
}
"""

import os
import json
import string
from typing import List, Dict, Any, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForTokenClassification

# ---------- Config ----------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ARTIFACT_DIR = "artifacts"
INTENT_DIR = os.path.join(ARTIFACT_DIR, "intent_model")
SLOT_DIR = os.path.join(ARTIFACT_DIR, "slot_model")

# Fallback / returned top-k
DEFAULT_FALLBACK_THRESHOLD = 0.6
DEFAULT_TOP_K = 3
DEFAULT_CONFIDENCE_MARGIN = 0.15

# punctuation table for cleaning
PUNCT_TABLE = str.maketrans("", "", string.punctuation)

# ---------- Load models ----------
if not os.path.isdir(INTENT_DIR) or not os.path.isdir(SLOT_DIR):
    raise FileNotFoundError("Expected artifacts/intent_model and artifacts/slot_model folders. "
                            "Run training script first.")

intent_tokenizer = AutoTokenizer.from_pretrained(INTENT_DIR, use_fast=True)
intent_model = AutoModelForSequenceClassification.from_pretrained(INTENT_DIR).to(DEVICE)
with open(os.path.join(INTENT_DIR, "label_map.json"), "r", encoding="utf-8") as f:
    intent_id2label = {int(k): v for k, v in json.load(f).items()}

slot_tokenizer = AutoTokenizer.from_pretrained(SLOT_DIR, use_fast=True)
slot_model = AutoModelForTokenClassification.from_pretrained(SLOT_DIR).to(DEVICE)
with open(os.path.join(SLOT_DIR, "slot_label_map.json"), "r", encoding="utf-8") as f:
    # slot_label_map might be dict of id->label or list; normalize to dict[int]=str
    raw = json.load(f)
    if isinstance(raw, dict):
        slot_id2label = {int(k): v for k, v in raw.items()}
    elif isinstance(raw, list):
        slot_id2label = {i: v for i, v in enumerate(raw)}
    else:
        raise ValueError("slot_label_map.json has unexpected format")

# ---------- Helpers ----------

def decode_bio(words: List[str], tags: List[str]) -> Dict[str, List[str]]:
    """Convert word-level BIO tags into a slot dictionary."""
    slots: Dict[str, List[str]] = {}
    cur_slot = None
    cur_tokens: List[str] = []

    def flush():
        nonlocal cur_slot, cur_tokens
        if cur_slot and cur_tokens:
            value = " ".join(cur_tokens).strip()
            if value:
                slots.setdefault(cur_slot, []).append(value)
        cur_slot = None
        cur_tokens = []

    for w, tag in zip(words, tags):
        if tag == "O" or tag is None:
            flush()
            continue
        if "-" not in tag:
            flush()
            continue
        prefix, slot = tag.split("-", 1)
        if prefix == "B":
            flush()
            cur_slot = slot
            cur_tokens = [w]
        elif prefix == "I":
            if cur_slot == slot:
                cur_tokens.append(w)
            else:
                # treat as B if inconsistent
                flush()
                cur_slot = slot
                cur_tokens = [w]
        else:
            flush()
    flush()
    return slots

def merge_wordpieces_and_tags(tokenizer, enc_inputs, pred_ids, id2label) -> Tuple[List[str], List[str]]:
    """
    Convert token-level model outputs (with offsets) into word-level tokens and BIO tags.
    Uses offset_mapping to detect token boundaries and merges subword pieces.
    Returns (words, tags).
    """
    # enc_inputs expected to contain 'input_ids' and 'offset_mapping'
    offset_mapping = enc_inputs["offset_mapping"].squeeze(0).cpu().tolist()
    input_ids = enc_inputs["input_ids"].squeeze(0).cpu().tolist()
    tokens = tokenizer.convert_ids_to_tokens(input_ids)

    words: List[str] = []
    tags: List[str] = []

    current_word = ""
    current_tag = "O"
    last_end = -1

    for tok, pred_id, off in zip(tokens, pred_ids, offset_mapping):
        start, end = off
        # skip special tokens (offset (0,0) or start==end)
        if start == 0 and end == 0:
            continue
        if start >= last_end and (last_end == -1 or start >= last_end):
            # new token boundary
            if current_word:
                # flush previous
                cleaned = current_word.translate(PUNCT_TABLE).strip()
                if cleaned:
                    words.append(cleaned)
                    tags.append(current_tag if current_tag is not None else "O")
            # start new
            piece = tok
            if piece.startswith("##"):  # wordpiece style
                piece = piece[2:]
            current_word = piece
            current_tag = id2label.get(int(pred_id), "O")
        else:
            # continuation of previous token (subword)
            piece = tok
            if piece.startswith("##"):
                piece = piece[2:]
            current_word = current_word + piece
            # prefer a non-O tag if present
            new_tag = id2label.get(int(pred_id), "O")
            if current_tag == "O" and new_tag != "O":
                current_tag = new_tag
        last_end = end

    # flush last
    if current_word:
        cleaned = current_word.translate(PUNCT_TABLE).strip()
        if cleaned:
            words.append(cleaned)
            tags.append(current_tag if current_tag is not None else "O")

    # final cleanup: remove empty and normalize tags
    filtered_words = []
    filtered_tags = []
    for w, t in zip(words, tags):
        w2 = w.strip()
        if not w2:
            continue
        filtered_words.append(w2)
        filtered_tags.append(t if t is not None else "O")
    return filtered_words, filtered_tags

def get_top_k_intents(logits, k=3) -> List[Tuple[str, float]]:
    """Return list of (label, confidence) sorted desc."""
    probs = F.softmax(logits, dim=-1).cpu().tolist()[0]  # logits shape (1, num_labels)
    enumerated = list(enumerate(probs))
    enumerated.sort(key=lambda x: x[1], reverse=True)
    topk = enumerated[:k]
    return [(intent_id2label[i], float(p)) for i, p in topk]

# ---------- Predict function ----------

def predict(
    utterance: str,
    fallback_threshold: float = DEFAULT_FALLBACK_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
    confidence_margin: float = DEFAULT_CONFIDENCE_MARGIN
) -> Dict[str, Any]:
    # --- Intent inference ---
    enc = intent_tokenizer(utterance, return_tensors="pt", truncation=True, max_length=128).to(DEVICE)
    with torch.no_grad():
        out = intent_model(**enc)
        logits = out.logits  # shape (1, num_labels)
    topk = get_top_k_intents(logits, k=top_k)
    top1_label, top1_conf = topk[0]

    # fallback decision: fallback if top1_conf < threshold AND margin to next is small (uncertain)
    fallback = False
    if top1_conf < fallback_threshold:
        if len(topk) > 1:
            margin = top1_conf - topk[1][1]
            if margin < confidence_margin:
                fallback = True
        else:
            fallback = True

    if fallback:
        return {
            "intent": "fallback_to_human",
            "top_intents": topk,
            "slots": {},
            "confidence": float(top1_conf),
        }

    # --- Slot inference ---
    # Use slot tokenizer with offsets so we can merge subwords reliably
    slot_enc = slot_tokenizer(
        utterance,
        return_offsets_mapping=True,
        return_attention_mask=True,
        return_tensors="pt",
        truncation=True,
        max_length=256
    ).to(DEVICE)

    with torch.no_grad():
        slot_out = slot_model(**{k: v for k, v in slot_enc.items() if k in ("input_ids", "attention_mask")})
        slot_logits = slot_out.logits  # (1, seq_len, num_labels)
        slot_preds = torch.argmax(slot_logits, dim=-1).squeeze(0).cpu().tolist()  # seq_len

    # Merge subword tokens and align tags to readable tokens
    words, tags = merge_wordpieces_and_tags(slot_tokenizer, slot_enc, slot_preds, slot_id2label)
    slots = decode_bio(words, tags)

    return {
        "intent": top1_label,
        "top_intents": topk,
        "slots": slots,
        "confidence": float(top1_conf),
    }

# ---------- CLI demo ----------
if __name__ == "__main__":
    examples = [
        "I still haven't received my card, it's been a week.",
        "Please increase my credit limit to 20000",
        "I can't link my card to the app",
        "How do I locate my card?"
    ]
    for ex in examples:
        print(f">>> Input: {ex}")
        out = predict(ex)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        print("------")
