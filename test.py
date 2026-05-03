"""
test.py
Evaluates the best saved model on the held-out test set.
Reports: Average Loss, Perplexity, BLEU Score.

Usage:
  python test.py --data_dir ./data --weights_dir ./weights

Author : Abdul Aleem
Roll No: MSDS25022
"""

import os
import math
import argparse
import nltk

for pkg in ("punkt", "punkt_tab"):
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

import torch
import torch.nn as nn
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

from model      import MiniTransformer
from data_utils import get_tokenizer, build_dataloaders


def compute_perplexity(avg_loss: float) -> float:
    return math.exp(min(avg_loss, 20))


def compute_bleu(references: list, hypotheses: list) -> float:
    smoother = SmoothingFunction().method1
    return round(corpus_bleu(references, hypotheses, smoothing_function=smoother) * 100, 4)


def run_test(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[test] Device: {device}")

    # ── load checkpoint ───────────────────────────────────────
    ckpt_path = os.path.join(args.weights_dir, "best_model.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"No checkpoint found at {ckpt_path}. Run train.py first.")

    ckpt = torch.load(ckpt_path, map_location=device)
    cfg  = ckpt["model_cfg"]
    print(f"[test] Loaded checkpoint from epoch {ckpt['epoch']}  (val_loss={ckpt['val_loss']:.4f})")

    # ── tokenizer ─────────────────────────────────────────────
    tokenizer = get_tokenizer(args.tokenizer)

    # ── model ─────────────────────────────────────────────────
    model = MiniTransformer(**cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # ── test data loader ──────────────────────────────────────
    _, _, test_loader = build_dataloaders(
        data_dir    = args.data_dir,
        tokenizer   = tokenizer,
        sample_size = args.sample_size,
        max_length  = cfg["max_len"],
        batch_size  = args.batch_size,
    )

    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    total_loss = 0.0
    all_refs   = []
    all_hyps   = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            logits = model(inputs)
            loss   = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
            total_loss += loss.item()

            preds = logits.argmax(dim=-1)
            for pred_seq, label_seq in zip(preds, labels):
                valid = label_seq != -100
                all_hyps.append(pred_seq[valid].cpu().tolist())
                all_refs.append([label_seq[valid].cpu().tolist()])

    avg_loss = total_loss / len(test_loader)
    ppl      = compute_perplexity(avg_loss)
    bleu     = compute_bleu(all_refs, all_hyps)

    print("\n" + "="*45)
    print("  TEST SET RESULTS")
    print("="*45)
    print(f"  Loss        : {avg_loss:.4f}")
    print(f"  Perplexity  : {ppl:.2f}")
    print(f"  BLEU Score  : {bleu:.2f}%")
    print("="*45)

    return {"loss": avg_loss, "perplexity": ppl, "bleu": bleu}


def parse_args():
    p = argparse.ArgumentParser(description="Test MiniTransformer QA model")
    p.add_argument("--data_dir",    type=str, default="./data")
    p.add_argument("--weights_dir", type=str, default="./weights")
    p.add_argument("--tokenizer",   type=str, default="openai-community/openai-gpt")
    p.add_argument("--sample_size", type=int, default=10000)
    p.add_argument("--batch_size",  type=int, default=32)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_test(args)
