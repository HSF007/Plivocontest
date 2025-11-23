import json
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from labels import ID2LABEL, label_is_pii
import os


def bio_to_spans(text, offsets, label_ids):
    spans = []
    current = None

    def close_span():
        if current:
            s, e, label = current
            if e > s:
                spans.append((s, e, label))

    for (start, end), lid in zip(offsets, label_ids):
        if start == end:
            continue

        tag = ID2LABEL[int(lid)]
        if tag == "O":
            close_span()
            current = None
            continue

        prefix, label = tag.split("-")

        if prefix == "B":
            close_span()
            current = (start, end, label)

        elif prefix == "I":
            if current and current[2] == label:
                current = (current[0], end, label)
            else:
                current = (start, end, label)

    close_span()
    return spans


def filter_pii_spans(spans, text):
    final = []
    for s, e, lab in spans:
        span_text = text[s:e].lower()

        if lab == "EMAIL" and ("@" not in span_text and " at " not in span_text):
            continue
        if lab == "CREDIT_CARD" and len(span_text.replace(" ", "")) < 12:
            continue
        if lab == "PHONE" and len(span_text.replace(" ", "")) < 8:
            continue
        if lab == "DATE" and any(x in span_text for x in ["one", "two", "three", "jan", "feb"]):
            pass  # keep
        final.append((s, e, lab))
    return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="out")
    ap.add_argument("--input", default="data/dev.jsonl")
    ap.add_argument("--output", default="out/dev_pred.json")
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
    model.to(args.device)
    model.eval()

    results = {}

    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            text = obj["text"]
            uid = obj["id"]

            enc = tokenizer(
                text,
                return_offsets_mapping=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            offsets = enc["offset_mapping"][0].tolist()
            input_ids = enc["input_ids"].to(args.device)
            attention_mask = enc["attention_mask"].to(args.device)

            with torch.no_grad():
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = out.logits[0]
                pred_ids = logits.argmax(dim=-1).cpu().tolist()

            spans = bio_to_spans(text, offsets, pred_ids)
            spans = filter_pii_spans(spans, text)

            ents = []
            for s, e, lab in spans:
                ents.append({
                    "start": int(s),
                    "end": int(e),
                    "label": lab,
                    "pii": bool(label_is_pii(lab)),
                })
            results[uid] = ents

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Wrote predictions to {args.output}")
