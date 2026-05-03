"""
train.py
Training script for the MiniTransformer QA model.

Includes:
  - CrossEntropyLoss
  - AdamW optimizer
  - CosineAnnealingLR scheduler
  - EarlyStopping on validation loss
  - Model checkpointing (best loss + best perplexity)
  - Perplexity and BLEU metric logging every epoch
  - Loss + metric plots saved to graphs/

Usage:
  python train.py --data_dir ./data --epochs 20 --batch_size 32

Author : Abdul Aleem
Roll No: MSDS25022
"""

import os
import math
import argparse
import json
import nltk

# download required nltk data quietly on first run
for pkg in ("punkt", "punkt_tab"):
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

from model      import MiniTransformer
from data_utils import get_tokenizer, build_dataloaders, BOS, EOS, SEP


# ──────────────────────────────────────────────────────────────
#  Utility: Perplexity
# ──────────────────────────────────────────────────────────────

def compute_perplexity(avg_loss: float) -> float:
    """Perplexity = exp(average cross-entropy loss)."""
    return math.exp(min(avg_loss, 20))   # clip to avoid overflow


# ──────────────────────────────────────────────────────────────
#  Utility: BLEU  (token-level, corpus)
# ──────────────────────────────────────────────────────────────

def compute_bleu(references: list, hypotheses: list) -> float:
    """
    Corpus-level BLEU score.
    references  : list of list of reference token id lists
    hypotheses  : list of hypothesis token id lists
    """
    smoother = SmoothingFunction().method1
    score    = corpus_bleu(references, hypotheses, smoothing_function=smoother)
    return round(score * 100, 4)   # return as percentage


# ──────────────────────────────────────────────────────────────
#  EarlyStopping helper
# ──────────────────────────────────────────────────────────────

class EarlyStopping:
    """
    Stops training when validation loss stops improving.
    patience : how many epochs to wait before stopping
    delta    : minimum change to count as an improvement
    """
    def __init__(self, patience: int = 4, delta: float = 1e-4):
        self.patience  = patience
        self.delta     = delta
        self.best_loss = float('inf')
        self.counter   = 0
        self.triggered = False

    def step(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.delta:
            self.best_loss = val_loss
            self.counter   = 0
        else:
            self.counter  += 1
            print(f"  [EarlyStopping] No improvement for {self.counter}/{self.patience} epochs")
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered


# ──────────────────────────────────────────────────────────────
#  One epoch of training
# ──────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device, scheduler=None):
    model.train()
    total_loss = 0.0
    all_refs   = []
    all_hyps   = []
    scaler     = torch.amp.GradScaler()          # mixed precision scaler

    for step, (inputs, labels) in enumerate(loader):
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        with torch.amp.autocast(device_type="cuda"):   # fp16 forward pass
            logits = model(inputs)
            loss   = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

        with torch.no_grad():
            preds = logits.argmax(dim=-1)
            for pred_seq, label_seq in zip(preds, labels):
                valid = label_seq != -100
                all_hyps.append(pred_seq[valid].cpu().tolist())
                all_refs.append([label_seq[valid].cpu().tolist()])

        if (step + 1) % 50 == 0:
            running_ppl = compute_perplexity(total_loss / (step + 1))
            print(f"    step {step+1}/{len(loader)}  loss={total_loss/(step+1):.4f}  ppl={running_ppl:.2f}")

    if scheduler is not None:
        scheduler.step()

    avg_loss = total_loss / len(loader)
    return avg_loss, compute_perplexity(avg_loss), compute_bleu(all_refs, all_hyps)

# ──────────────────────────────────────────────────────────────
#  Validation loop
# ──────────────────────────────────────────────────────────────

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_refs   = []
    all_hyps   = []

    with torch.no_grad():
        for inputs, labels in loader:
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

    avg_loss = total_loss / len(loader)
    ppl      = compute_perplexity(avg_loss)
    bleu     = compute_bleu(all_refs, all_hyps)
    return avg_loss, ppl, bleu


# ──────────────────────────────────────────────────────────────
#  Plotting
# ──────────────────────────────────────────────────────────────

def save_plots(history: dict, graphs_dir: str):
    os.makedirs(graphs_dir, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss curve
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], 'b-o', label='Train Loss')
    plt.plot(epochs, history["val_loss"],   'r-o', label='Val Loss')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(graphs_dir, "loss_curve.png"), dpi=150)
    plt.close()

    # Perplexity curve
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_ppl"], 'b-o', label='Train Perplexity')
    plt.plot(epochs, history["val_ppl"],   'r-o', label='Val Perplexity')
    plt.xlabel("Epoch")
    plt.ylabel("Perplexity")
    plt.title("Training vs Validation Perplexity")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(graphs_dir, "perplexity_curve.png"), dpi=150)
    plt.close()

    # BLEU curve
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_bleu"], 'b-o', label='Train BLEU')
    plt.plot(epochs, history["val_bleu"],   'r-o', label='Val BLEU')
    plt.xlabel("Epoch")
    plt.ylabel("BLEU (%)")
    plt.title("Training vs Validation BLEU Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(graphs_dir, "bleu_curve.png"), dpi=150)
    plt.close()

    print(f"[train] Plots saved to {graphs_dir}/")


# ──────────────────────────────────────────────────────────────
#  Main training function
# ──────────────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Device: {device}")

    # ── tokenizer & data ──────────────────────────────────────
    tokenizer = get_tokenizer(args.tokenizer)
    train_loader, val_loader, _ = build_dataloaders(
        data_dir    = args.data_dir,
        tokenizer   = tokenizer,
        sample_size = args.sample_size,
        max_length  = args.max_len,
        batch_size  = args.batch_size,
    )

    # ── model ─────────────────────────────────────────────────
    model = MiniTransformer(
        vocab_size = len(tokenizer),
        d_model    = args.d_model,
        n_heads    = args.n_heads,
        n_layers   = args.n_layers,
        d_ff       = args.d_ff,
        max_len    = args.max_len,
        dropout    = args.dropout,
        pad_idx    = tokenizer.pad_token_id,
    ).to(device)

    # ── loss, optimizer, scheduler ───────────────────────────
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    early_stop = EarlyStopping(patience=args.patience)

    # ── training loop ────────────────────────────────────────
    history = {k: [] for k in ["train_loss","val_loss","train_ppl","val_ppl","train_bleu","val_bleu"]}
    best_val_loss = float('inf')

    os.makedirs(args.weights_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        print(f"\n{'='*55}")
        print(f"  Epoch {epoch}/{args.epochs}")
        print(f"{'='*55}")

        tr_loss, tr_ppl, tr_bleu = train_one_epoch(
            model, train_loader, optimizer, criterion, device, scheduler
        )
        vl_loss, vl_ppl, vl_bleu = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_ppl"].append(tr_ppl)
        history["val_ppl"].append(vl_ppl)
        history["train_bleu"].append(tr_bleu)
        history["val_bleu"].append(vl_bleu)

        print(f"\n  TRAIN  loss={tr_loss:.4f}  ppl={tr_ppl:.2f}  bleu={tr_bleu:.2f}%")
        print(f"  VAL    loss={vl_loss:.4f}  ppl={vl_ppl:.2f}  bleu={vl_bleu:.2f}%")

        # ── checkpointing ──────────────────────────────────────
        if vl_loss < best_val_loss:
            best_val_loss = vl_loss
            ckpt_path = os.path.join(args.weights_dir, "best_model.pt")
            torch.save({
                "epoch":      epoch,
                "model_state": model.state_dict(),
                "val_loss":   vl_loss,
                "val_ppl":    vl_ppl,
                "val_bleu":   vl_bleu,
                "model_cfg": {
                    "vocab_size": len(tokenizer),
                    "d_model":    args.d_model,
                    "n_heads":    args.n_heads,
                    "n_layers":   args.n_layers,
                    "d_ff":       args.d_ff,
                    "max_len":    args.max_len,
                    "dropout":    args.dropout,
                    "pad_idx":    tokenizer.pad_token_id,
                }
            }, ckpt_path)
            print(f"  [ckpt] Best model saved → {ckpt_path}")

        # ── early stopping ─────────────────────────────────────
        if early_stop.step(vl_loss):
            print(f"\n[train] Early stopping triggered at epoch {epoch}.")
            break

    # ── save training history ────────────────────────────────
    history_path = os.path.join(args.weights_dir, "history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    save_plots(history, args.graphs_dir)

    print("\n[train] Training complete.")
    print(f"        Best val loss : {best_val_loss:.4f}")
    print(f"        Best val ppl  : {compute_perplexity(best_val_loss):.2f}")


# ──────────────────────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train MiniTransformer QA model")

    p.add_argument("--data_dir",    type=str,   default="./data",           help="Path to folder with CSVs")
    p.add_argument("--weights_dir", type=str,   default="./weights",        help="Where to save model checkpoints")
    p.add_argument("--graphs_dir",  type=str,   default="./graphs",         help="Where to save plots")
    p.add_argument("--tokenizer",   type=str,   default="openai-community/openai-gpt")

    p.add_argument("--sample_size", type=int,   default=10000)
    p.add_argument("--max_len",     type=int,   default=256)
    p.add_argument("--batch_size",  type=int,   default=32)
    p.add_argument("--epochs",      type=int,   default=20)
    p.add_argument("--patience",    type=int,   default=4)
    p.add_argument("--lr",          type=float, default=3e-4)

    p.add_argument("--d_model",     type=int,   default=256)
    p.add_argument("--n_heads",     type=int,   default=8)
    p.add_argument("--n_layers",    type=int,   default=4)
    p.add_argument("--d_ff",        type=int,   default=1024)
    p.add_argument("--dropout",     type=float, default=0.1)

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
