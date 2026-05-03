"""
MSDS25022_04_task1.py
All code in one file as required by the submission guidelines.
Contains: data pipeline, model architecture, training, testing, evaluation.

Author : Abdul Aleem
Roll No: MSDS25022
"""

# ══════════════════════════════════════════════════════════════
#  IMPORTS
# ══════════════════════════════════════════════════════════════

import os
import re
import math
import json
import argparse
import nltk

for _pkg in ("punkt", "punkt_tab"):
    try:
        nltk.download(_pkg, quiet=True)
    except Exception:
        pass

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from torch.utils.data        import Dataset, DataLoader
from transformers            import AutoTokenizer
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction


# ══════════════════════════════════════════════════════════════
#  SECTION 1 — CONSTANTS & SPECIAL TOKENS
# ══════════════════════════════════════════════════════════════

BOS_TOKEN  = "<Abdul_MSDS25022>"
EOS_TOKEN  = "</Abdul_MSDS25022>"
SEP_TOKEN  = "[SEP]"
CODE_TOKEN = "[code]"


# ══════════════════════════════════════════════════════════════
#  SECTION 2 — DATA UTILITIES
# ══════════════════════════════════════════════════════════════

def load_dataset(data_dir: str, sample_size: int = 10000) -> pd.DataFrame:
    q_df = pd.read_csv(
        os.path.join(data_dir, "Questions.csv"),
        encoding="latin1", usecols=["Id", "Title", "Body", "AcceptedAnswerId"]
    )
    a_df = pd.read_csv(
        os.path.join(data_dir, "Answers.csv"),
        encoding="latin1", usecols=["Id", "Body"]
    )
    q_df = q_df.dropna(subset=["AcceptedAnswerId"]).copy()
    q_df["AcceptedAnswerId"] = q_df["AcceptedAnswerId"].astype(int)

    merged = q_df.merge(
        a_df.rename(columns={"Id": "AnsId", "Body": "AnsBody"}),
        left_on="AcceptedAnswerId", right_on="AnsId", how="inner"
    ).rename(columns={"Title": "title", "Body": "body", "AnsBody": "answer"})[
        ["title", "body", "answer"]
    ].dropna().reset_index(drop=True)

    if len(merged) > sample_size:
        merged = merged.sample(n=sample_size, random_state=42).reset_index(drop=True)
    print(f"[data] Loaded {len(merged)} QA pairs.")
    return merged


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r'<pre[^>]*>.*?</pre>', f' {CODE_TOKEN} ', text, flags=re.DOTALL)
    text = re.sub(r'<code[^>]*>.*?</code>', f' {CODE_TOKEN} ', text, flags=re.DOTALL)
    text = re.sub(r'<[^>]+>', ' ', text)
    for e, c in {'&amp;':'&','&lt;':'<','&gt;':'>','&quot;':'"','&#39;':"'",'&nbsp;':' '}.items():
        text = text.replace(e, c)
    text = text.lower()
    text = text.encode('ascii', errors='ignore').decode('ascii')
    text = re.sub(r'[^a-z0-9\s\.\,\?\!\:\;\-\(\)\[\]\{\}\"\'\/\\_\+\=\*\#\@\%]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def build_sequence(title, body, answer):
    return f"{BOS_TOKEN} {clean_text(title)} {clean_text(body)} {SEP_TOKEN} {clean_text(answer)} {EOS_TOKEN}"


def split_data(df, val_ratio=0.10, test_ratio=0.10):
    train_val, test_df = train_test_split(df, test_size=test_ratio, random_state=42)
    adj_val = val_ratio / (1.0 - test_ratio)
    train_df, val_df = train_test_split(train_val, test_size=adj_val, random_state=42)
    for n, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
        print(f"[data]  {n:5s} → {len(d):,} samples")
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def get_tokenizer(model_name="openai-community/openai-gpt"):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.add_special_tokens({
        "bos_token": BOS_TOKEN, "eos_token": EOS_TOKEN,
        "additional_special_tokens": [SEP_TOKEN, CODE_TOKEN]
    })
    print(f"[data] Vocab size: {len(tok):,}")
    return tok


class QADataset(Dataset):
    def __init__(self, df, tokenizer, max_length=256):
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.sequences  = [
            build_sequence(r.title, r.body, r.answer) for _, r in df.iterrows()
        ]

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        enc    = self.tokenizer(
            self.sequences[idx], max_length=self.max_length,
            truncation=True, padding="max_length", return_tensors="pt"
        )
        ids    = enc["input_ids"].squeeze(0)
        inputs = ids[:-1].clone()
        labels = ids[1:].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        return inputs, labels


def build_dataloaders(data_dir, tokenizer, sample_size=10000, max_length=256, batch_size=32, num_workers=0):
    df = load_dataset(data_dir, sample_size)
    train_df, val_df, test_df = split_data(df)
    make = lambda d, shuf: DataLoader(
        QADataset(d, tokenizer, max_length),
        batch_size=batch_size, shuffle=shuf, num_workers=num_workers, pin_memory=True
    )
    return make(train_df, True), make(val_df, False), make(test_df, False)


# ══════════════════════════════════════════════════════════════
#  SECTION 3 — MODEL
# ══════════════════════════════════════════════════════════════

def scaled_dot_product_attention(Q, K, V, mask=None, drop=None):
    d_k    = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    w = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
    if drop: w = drop(w)
    return torch.matmul(w, V), w


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model  = d_model
        self.n_heads  = n_heads
        self.head_dim = d_model // n_heads
        self.qkv      = nn.Linear(d_model, 3*d_model, bias=False)
        self.out      = nn.Linear(d_model, d_model,   bias=False)
        self.drop     = nn.Dropout(dropout)

    def _split(self, x):
        B, T, _ = x.shape
        return x.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, mask=None):
        B, T, _ = x.shape
        Q, K, V = self.qkv(x).chunk(3, dim=-1)
        Q, K, V = self._split(Q), self._split(K), self._split(V)
        ctx, _  = scaled_dot_product_attention(Q, K, V, mask, self.drop)
        return self.out(ctx.transpose(1,2).contiguous().view(B, T, self.d_model))


class FeedForwardNetwork(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )
    def forward(self, x): return self.net(x)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return self.drop(x + self.pe[:, :x.size(1), :])


class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.n1   = nn.LayerNorm(d_model)
        self.n2   = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff   = FeedForwardNetwork(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.drop(self.attn(self.n1(x), mask))
        x = x + self.drop(self.ff(self.n2(x)))
        return x


class MiniTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_heads=8, n_layers=4,
                 d_ff=1024, max_len=256, dropout=0.1, pad_idx=0):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.emb     = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos     = PositionalEncoding(d_model, max_len, dropout)
        self.blocks  = nn.ModuleList([DecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm    = nn.LayerNorm(d_model)
        self.proj    = nn.Linear(d_model, vocab_size, bias=False)
        self.proj.weight = self.emb.weight
        self._init()
        print(f"[model] {sum(p.numel() for p in self.parameters() if p.requires_grad):,} params")

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding): nn.init.normal_(m.weight, 0, 0.02)
            elif isinstance(m, nn.LayerNorm): nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def _mask(self, T, dev):
        return torch.tril(torch.ones(T, T, device=dev)).unsqueeze(0).unsqueeze(0)

    def forward(self, x):
        B, T = x.shape
        out  = self.pos(self.emb(x) * math.sqrt(self.d_model))
        mask = self._mask(T, x.device)
        for blk in self.blocks: out = blk(out, mask)
        return self.proj(self.norm(out))


# ══════════════════════════════════════════════════════════════
#  SECTION 4 — TRAINING HELPERS
# ══════════════════════════════════════════════════════════════

def perplexity(loss): return math.exp(min(loss, 20))

def bleu_score(refs, hyps):
    return round(corpus_bleu(refs, hyps, smoothing_function=SmoothingFunction().method1) * 100, 4)


class EarlyStopping:
    def __init__(self, patience=4, delta=1e-4):
        self.patience  = patience
        self.delta     = delta
        self.best      = float('inf')
        self.counter   = 0
        self.triggered = False

    def step(self, val_loss):
        if val_loss < self.best - self.delta:
            self.best    = val_loss
            self.counter = 0
        else:
            self.counter += 1
            print(f"  [ES] {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered


def train_epoch(model, loader, optim, crit, device, sched=None):
    model.train()
    total = 0; refs = []; hyps = []
    for step, (inp, lbl) in enumerate(loader):
        inp, lbl = inp.to(device), lbl.to(device)
        optim.zero_grad()
        logits = model(inp)
        loss   = crit(logits.reshape(-1, logits.size(-1)), lbl.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        total += loss.item()
        with torch.no_grad():
            preds = logits.argmax(-1)
            for p, l in zip(preds, lbl):
                v = l != -100; hyps.append(p[v].cpu().tolist()); refs.append([l[v].cpu().tolist()])
        if (step+1) % 50 == 0:
            print(f"    step {step+1}/{len(loader)}  loss={total/(step+1):.4f}")
    if sched: sched.step()
    avg = total / len(loader)
    return avg, perplexity(avg), bleu_score(refs, hyps)


def eval_epoch(model, loader, crit, device):
    model.eval(); total = 0; refs = []; hyps = []
    with torch.no_grad():
        for inp, lbl in loader:
            inp, lbl = inp.to(device), lbl.to(device)
            logits   = model(inp)
            total   += crit(logits.reshape(-1, logits.size(-1)), lbl.reshape(-1)).item()
            preds    = logits.argmax(-1)
            for p, l in zip(preds, lbl):
                v = l != -100; hyps.append(p[v].cpu().tolist()); refs.append([l[v].cpu().tolist()])
    avg = total / len(loader)
    return avg, perplexity(avg), bleu_score(refs, hyps)


def save_plots(hist, graphs_dir):
    os.makedirs(graphs_dir, exist_ok=True)
    epochs = range(1, len(hist["train_loss"]) + 1)

    for key, title, ylabel in [
        (("train_loss",  "val_loss"),  "Loss Curve",        "Loss"),
        (("train_ppl",   "val_ppl"),   "Perplexity Curve",  "Perplexity"),
        (("train_bleu",  "val_bleu"),  "BLEU Score Curve",  "BLEU (%)"),
    ]:
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, hist[key[0]], 'b-o', label=f'Train {ylabel}')
        plt.plot(epochs, hist[key[1]], 'r-o', label=f'Val {ylabel}')
        plt.xlabel("Epoch"); plt.ylabel(ylabel); plt.title(title)
        plt.legend(); plt.tight_layout()
        fname = title.lower().replace(" ", "_") + ".png"
        plt.savefig(os.path.join(graphs_dir, fname), dpi=150)
        plt.close()
    print(f"[viz] Plots saved → {graphs_dir}/")


# ══════════════════════════════════════════════════════════════
#  SECTION 5 — INFERENCE
# ══════════════════════════════════════════════════════════════

def top_k_sample(logits, k, temperature=1.0):
    logits = logits / temperature
    vals, idx = torch.topk(logits, k)
    probs = F.softmax(vals, dim=-1)
    return idx[torch.multinomial(probs, 1)].item()


def top_p_sample(logits, p, temperature=1.0):
    logits = logits / temperature
    probs  = F.softmax(logits, dim=-1)
    sorted_p, sorted_i = torch.sort(probs, descending=True)
    cum = torch.cumsum(sorted_p, dim=-1)
    sorted_p[cum - sorted_p > p] = 0.0
    sorted_p /= sorted_p.sum()
    return sorted_i[torch.multinomial(sorted_p, 1)].item()


def generate_answer(model, tokenizer, title, body, device,
                    mode="top_p", top_k=50, top_p=0.92, temperature=0.8, max_new=150):
    model.eval()
    prompt   = f"{BOS_TOKEN} {clean_text(title)} {clean_text(body)} {SEP_TOKEN}"
    ids      = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
    eos_id   = tokenizer.eos_token_id
    generated = []

    with torch.no_grad():
        for _ in range(max_new):
            ctx    = ids[:, -model.max_len:]
            logits = model(ctx)[0, -1, :]

            if   mode == "greedy": nid = logits.argmax().item()
            elif mode == "top_k":  nid = top_k_sample(logits, top_k, temperature)
            else:                  nid = top_p_sample(logits, top_p, temperature)

            if nid == eos_id: break
            generated.append(nid)
            ids = torch.cat([ids, torch.tensor([[nid]], device=device)], dim=1)

    return tokenizer.decode(generated, skip_special_tokens=True).strip()


# ══════════════════════════════════════════════════════════════
#  SECTION 6 — MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════

def run_training(args):
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = get_tokenizer(args.tokenizer)
    train_ldr, val_ldr, test_ldr = build_dataloaders(
        args.data_dir, tokenizer, args.sample_size, args.max_len, args.batch_size
    )

    model = MiniTransformer(
        vocab_size=len(tokenizer), d_model=args.d_model, n_heads=args.n_heads,
        n_layers=args.n_layers, d_ff=args.d_ff, max_len=args.max_len,
        dropout=args.dropout, pad_idx=tokenizer.pad_token_id
    ).to(device)

    crit   = nn.CrossEntropyLoss(ignore_index=-100)
    optim  = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs, eta_min=1e-6)
    es     = EarlyStopping(patience=args.patience)

    os.makedirs(args.weights_dir, exist_ok=True)
    hist     = {k: [] for k in ["train_loss","val_loss","train_ppl","val_ppl","train_bleu","val_bleu"]}
    best_vl  = float('inf')

    for epoch in range(1, args.epochs + 1):
        print(f"\n{'='*55}\n  Epoch {epoch}/{args.epochs}\n{'='*55}")
        tl, tp, tb = train_epoch(model, train_ldr, optim, crit, device, sched)
        vl, vp, vb = eval_epoch(model, val_ldr, crit, device)

        for k, v in zip(hist.keys(), [tl, vl, tp, vp, tb, vb]): hist[k].append(v)

        print(f"\n  TRAIN  loss={tl:.4f}  ppl={tp:.2f}  bleu={tb:.2f}%")
        print(f"  VAL    loss={vl:.4f}  ppl={vp:.2f}  bleu={vb:.2f}%")

        if vl < best_vl:
            best_vl = vl
            torch.save({
                "epoch": epoch, "model_state": model.state_dict(),
                "val_loss": vl, "val_ppl": vp, "val_bleu": vb,
                "model_cfg": dict(vocab_size=len(tokenizer), d_model=args.d_model,
                                  n_heads=args.n_heads, n_layers=args.n_layers,
                                  d_ff=args.d_ff, max_len=args.max_len,
                                  dropout=args.dropout, pad_idx=tokenizer.pad_token_id)
            }, os.path.join(args.weights_dir, "best_model.pt"))
            print(f"  [ckpt] Saved best model")

        if es.step(vl): print(f"[ES] Early stop at epoch {epoch}"); break

    with open(os.path.join(args.weights_dir, "history.json"), "w") as f:
        json.dump(hist, f, indent=2)
    save_plots(hist, args.graphs_dir)
    print(f"\n[train] Done. Best val loss={best_vl:.4f}")


def run_testing(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt   = torch.load(os.path.join(args.weights_dir, "best_model.pt"), map_location=device)
    tok    = get_tokenizer(args.tokenizer)
    model  = MiniTransformer(**ckpt["model_cfg"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    _, _, test_ldr = build_dataloaders(
        args.data_dir, tok, args.sample_size, ckpt["model_cfg"]["max_len"], args.batch_size
    )
    crit = nn.CrossEntropyLoss(ignore_index=-100)
    loss, ppl, bleu = eval_epoch(model, test_ldr, crit, device)
    print(f"\n{'='*45}\n  TEST RESULTS\n{'='*45}")
    print(f"  Loss: {loss:.4f}  |  PPL: {ppl:.2f}  |  BLEU: {bleu:.2f}%\n{'='*45}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode",        type=str,   default="train", choices=["train","test","eval"])
    p.add_argument("--data_dir",    type=str,   default="./data")
    p.add_argument("--weights_dir", type=str,   default="./weights")
    p.add_argument("--graphs_dir",  type=str,   default="./graphs")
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
    if   args.mode == "train": run_training(args)
    elif args.mode == "test":  run_testing(args)
    elif args.mode == "eval":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt   = torch.load(os.path.join(args.weights_dir, "best_model.pt"), map_location=device)
        tok    = get_tokenizer(args.tokenizer)
        model  = MiniTransformer(**ckpt["model_cfg"]).to(device)
        model.load_state_dict(ckpt["model_state"])
        print("Type 'quit' to exit.")
        while True:
            title = input("Title : ").strip()
            if title.lower() in ("quit","exit","q"): break
            body  = input("Body  : ").strip()
            ans   = generate_answer(model, tok, title, body, device)
            print(f"\nAnswer: {ans}\n")
