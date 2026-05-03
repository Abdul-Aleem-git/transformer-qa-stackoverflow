"""
test_eval.py
Interactive QA inference using the trained MiniTransformer.
Supports greedy decoding, top-k sampling, and top-p (nucleus) sampling.

Usage:
  python test_eval.py --weights_dir ./weights
  python test_eval.py --weights_dir ./weights --mode top_p --top_p 0.92

Author : Abdul Aleem
Roll No: MSDS25022
"""

import os
import argparse

import torch
import torch.nn.functional as F

from model      import MiniTransformer
from data_utils import get_tokenizer, clean_text, BOS, EOS, SEP


# ──────────────────────────────────────────────────────────────
#  Decoding strategies
# ──────────────────────────────────────────────────────────────

def greedy_decode(logits: torch.Tensor) -> int:
    """Pick the token with the highest probability."""
    return logits.argmax(dim=-1).item()


def top_k_sample(logits: torch.Tensor, k: int, temperature: float = 1.0) -> int:
    """
    Keep only the top-k tokens, zero out the rest, then sample.
    Lower temperature → more deterministic.
    """
    logits = logits / temperature
    top_k_vals, top_k_idx = torch.topk(logits, k)
    probs = F.softmax(top_k_vals, dim=-1)
    chosen = torch.multinomial(probs, num_samples=1)
    return top_k_idx[chosen].item()


def top_p_sample(logits: torch.Tensor, p: float, temperature: float = 1.0) -> int:
    """
    Nucleus sampling: keep the smallest set of tokens whose cumulative
    probability exceeds p, then sample from those.
    This adapts the vocabulary size dynamically per step.
    """
    logits = logits / temperature
    probs  = F.softmax(logits, dim=-1)

    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)

    # remove tokens that push cumulative sum above p
    mask = cumulative - sorted_probs > p
    sorted_probs[mask] = 0.0
    sorted_probs /= sorted_probs.sum()

    chosen = torch.multinomial(sorted_probs, num_samples=1)
    return sorted_idx[chosen].item()


# ──────────────────────────────────────────────────────────────
#  Answer generation
# ──────────────────────────────────────────────────────────────

def generate_answer(
    model,
    tokenizer,
    question_title: str,
    question_body:  str,
    device:         torch.device,
    mode:           str   = "top_p",
    top_k:          int   = 50,
    top_p:          float = 0.92,
    temperature:    float = 0.8,
    max_new_tokens: int   = 150,
) -> str:
    """
    Given a question (title + body), generates an answer token by token
    using autoregressive decoding.

    The prompt fed to the model is:
        <Abdul_MSDS25022> <cleaned question> [SEP]

    The model then continues from [SEP] onward.
    """
    model.eval()

    # build the prompt — same format as training sequences
    clean_q = clean_text(question_title) + " " + clean_text(question_body)
    prompt   = f"{BOS} {clean_q} {SEP}"

    enc       = tokenizer(prompt, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)              # (1, prompt_len)

    eos_id = tokenizer.eos_token_id
    generated = []

    with torch.no_grad():
        for _ in range(max_new_tokens):
            # only feed up to max_len tokens to the model
            context = input_ids[:, -model.max_len:]
            logits  = model(context)                    # (1, T, vocab)
            next_logits = logits[0, -1, :]              # last position

            if mode == "greedy":
                next_id = greedy_decode(next_logits)
            elif mode == "top_k":
                next_id = top_k_sample(next_logits, k=top_k, temperature=temperature)
            else:
                # default: nucleus / top-p
                next_id = top_p_sample(next_logits, p=top_p, temperature=temperature)

            if next_id == eos_id:
                break

            generated.append(next_id)
            next_tensor = torch.tensor([[next_id]], device=device)
            input_ids   = torch.cat([input_ids, next_tensor], dim=1)

    # decode generated tokens back to string
    answer = tokenizer.decode(generated, skip_special_tokens=True)
    return answer.strip()


# ──────────────────────────────────────────────────────────────
#  Interactive loop
# ──────────────────────────────────────────────────────────────

def interactive_session(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[eval] Device: {device}")

    # ── load checkpoint ───────────────────────────────────────
    ckpt_path = os.path.join(args.weights_dir, "best_model.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}. Run train.py first.")

    ckpt = torch.load(ckpt_path, map_location=device)
    cfg  = ckpt["model_cfg"]

    tokenizer = get_tokenizer(args.tokenizer)
    model     = MiniTransformer(**cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    print(f"\n[eval] Model loaded — checkpoint from epoch {ckpt['epoch']}")
    print(f"[eval] Decoding mode : {args.mode}")
    print(f"[eval] Type 'quit' to exit.\n")

    while True:
        print("-" * 55)
        title = input("Question Title  : ").strip()
        if title.lower() in ("quit", "exit", "q"):
            print("[eval] Exiting.")
            break
        body = input("Question Body   : ").strip()

        print("\nGenerating answer ...\n")
        answer = generate_answer(
            model       = model,
            tokenizer   = tokenizer,
            question_title = title,
            question_body  = body,
            device      = device,
            mode        = args.mode,
            top_k       = args.top_k,
            top_p       = args.top_p,
            temperature = args.temperature,
            max_new_tokens = args.max_new_tokens,
        )
        print(f"Answer:\n  {answer}\n")


# ──────────────────────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Interactive QA with MiniTransformer")
    p.add_argument("--weights_dir",    type=str,   default="./weights")
    p.add_argument("--tokenizer",      type=str,   default="openai-community/openai-gpt")
    p.add_argument("--mode",           type=str,   default="top_p",
                   choices=["greedy", "top_k", "top_p"])
    p.add_argument("--top_k",          type=int,   default=50)
    p.add_argument("--top_p",          type=float, default=0.92)
    p.add_argument("--temperature",    type=float, default=0.8)
    p.add_argument("--max_new_tokens", type=int,   default=150)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    interactive_session(args)
