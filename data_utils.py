"""
data_utils.py  —  QA data pipeline for Stack Overflow Python dataset.

Handles everything from raw CSVs to ready-to-use PyTorch DataLoaders.
Uses chunked reading so large files never blow up RAM.

Author : Abdul Aleem  |  Roll: MSDS25022
"""

import re, os
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

# ── boundary tokens (unique to this submission) ───────────────
BOS = "<Abdul_MSDS25022>"
EOS = "</Abdul_MSDS25022>"
SEP = "[SEP]"
CODE = "[code]"


# ─────────────────────────────────────────────────────────────
#  tiny helper — find a column regardless of capitalisation
# ─────────────────────────────────────────────────────────────
def _col(columns, options, required=True):
    lut = {c.lower(): c for c in columns}
    for opt in options:
        if opt.lower() in lut:
            return lut[opt.lower()]
    if required:
        raise KeyError(f"Expected one of {options} but got {list(columns)}")
    return None


# ─────────────────────────────────────────────────────────────
#  1. Load CSVs with chunked reading to stay within RAM limits
# ─────────────────────────────────────────────────────────────
def _read_chunked(path, usecols, needed_rows, chunksize=50_000):
    """
    Reads a CSV in chunks and stops as soon as we have enough rows.
    Avoids loading 400k-row files entirely into memory.
    """
    parts = []
    collected = 0
    for chunk in pd.read_csv(path, encoding="latin1",
                             usecols=usecols, chunksize=chunksize):
        parts.append(chunk)
        collected += len(chunk)
        if collected >= needed_rows * 3:   # collect 3x so merge has room
            break
    return pd.concat(parts, ignore_index=True)


def load_dataset(data_dir: str, sample_size: int = 10000) -> pd.DataFrame:
    """
    Merges Questions + Answers via ParentId.
    Keeps only the highest-scored answer per question.
    Returns DataFrame with columns [title, body, answer].
    """
    q_path = os.path.join(data_dir, "Questions.csv")
    a_path = os.path.join(data_dir, "Answers.csv")

    # peek at headers first (zero cost)
    q_hdr = pd.read_csv(q_path, encoding="latin1", nrows=0)
    a_hdr = pd.read_csv(a_path, encoding="latin1", nrows=0)
    print(f"[data] Q cols: {q_hdr.columns.tolist()}")
    print(f"[data] A cols: {a_hdr.columns.tolist()}")

    # map to standardised names
    q_id  = _col(q_hdr.columns, ["Id","id","question_id"])
    q_ttl = _col(q_hdr.columns, ["Title","title"])
    q_bdy = _col(q_hdr.columns, ["Body","body"])
    q_acc = _col(q_hdr.columns, ["AcceptedAnswerId","accepted_answer_id"], required=False)

    a_id  = _col(a_hdr.columns, ["Id","id","answer_id"])
    a_bdy = _col(a_hdr.columns, ["Body","body"])
    a_par = _col(a_hdr.columns, ["ParentId","parentid","parent_id","QuestionId"], required=False)
    a_scr = _col(a_hdr.columns, ["Score","score"], required=False)

    # read only the columns we actually need, stop early
    q_cols = [c for c in [q_id, q_ttl, q_bdy, q_acc] if c]
    a_cols = [c for c in [a_id, a_bdy, a_par, a_scr] if c]

    q_df = _read_chunked(q_path, q_cols, sample_size)
    a_df = _read_chunked(a_path, a_cols, sample_size * 3)

    # rename to fixed internal names
    q_df = q_df.rename(columns={q_id: "qid", q_ttl: "title", q_bdy: "body"})
    if q_acc:
        q_df = q_df.rename(columns={q_acc: "AcceptedId"})

    a_df = a_df.rename(columns={a_id: "aid", a_bdy: "answer"})
    if a_par: a_df = a_df.rename(columns={a_par: "ParentId"})
    if a_scr: a_df = a_df.rename(columns={a_scr: "score"})

    # ── merge ─────────────────────────────────────────────────
    if "AcceptedId" in q_df.columns:
        print("[data] merge via AcceptedAnswerId")
        q_df = q_df.dropna(subset=["AcceptedId"]).copy()
        q_df["AcceptedId"] = q_df["AcceptedId"].astype(int)
        merged = q_df.merge(a_df[["aid","answer"]],
                            left_on="AcceptedId", right_on="aid", how="inner")

    elif "ParentId" in a_df.columns:
        print("[data] merge via ParentId — picking best answer per question")
        # convert types safely
        a_df["ParentId"] = pd.to_numeric(a_df["ParentId"], errors="coerce")
        a_df = a_df.dropna(subset=["ParentId"]).copy()
        a_df["ParentId"] = a_df["ParentId"].astype(int)

        if "score" in a_df.columns:
            a_df = a_df.sort_values("score", ascending=False)
        a_best = a_df.drop_duplicates(subset=["ParentId"], keep="first")

        q_df["qid"] = pd.to_numeric(q_df["qid"], errors="coerce")
        merged = q_df.merge(a_best[["ParentId","answer"]],
                            left_on="qid", right_on="ParentId", how="inner")
    else:
        print("[data] no id overlap found — positional zip")
        n = min(len(q_df), len(a_df))
        merged = q_df.iloc[:n].copy().reset_index(drop=True)
        merged["answer"] = a_df["answer"].iloc[:n].values

    merged = (merged[["title","body","answer"]]
              .dropna()
              .reset_index(drop=True))

    if len(merged) > sample_size:
        merged = merged.sample(n=sample_size, random_state=42).reset_index(drop=True)

    print(f"[data] {len(merged):,} QA pairs ready.")
    return merged


# ─────────────────────────────────────────────────────────────
#  2. Text cleaning
# ─────────────────────────────────────────────────────────────
def clean_text(raw: str) -> str:
    if not isinstance(raw, str):
        return ""
    # swap code blocks for placeholder before stripping HTML
    raw = re.sub(r'<pre[^>]*>.*?</pre>',   f' {CODE} ', raw, flags=re.DOTALL)
    raw = re.sub(r'<code[^>]*>.*?</code>', f' {CODE} ', raw, flags=re.DOTALL)
    raw = re.sub(r'<[^>]+>', ' ', raw)
    for ent, ch in [('&amp;','&'),('&lt;','<'),('&gt;','>'),
                    ('&quot;','"'),('&#39;',"'"),('&nbsp;',' ')]:
        raw = raw.replace(ent, ch)
    raw = raw.lower()
    raw = raw.encode('ascii', errors='ignore').decode('ascii')
    raw = re.sub(r'[^a-z0-9\s.,?!:;\-(){}\[\]"\'/_+=*#@%]', ' ', raw)
    return re.sub(r'\s+', ' ', raw).strip()


def make_sequence(title: str, body: str, answer: str) -> str:
    """
    Format:  BOS  <question>  SEP  <answer>  EOS
    At inference time the model is given everything up to SEP
    and asked to continue.
    """
    q = clean_text(title) + " " + clean_text(body)
    a = clean_text(answer)
    return f"{BOS} {q} {SEP} {a} {EOS}"


# ─────────────────────────────────────────────────────────────
#  3. Train / Val / Test split  (test carved out first)
# ─────────────────────────────────────────────────────────────
def split_data(df, val=0.10, test=0.10):
    tv, te  = train_test_split(df, test_size=test, random_state=42)
    tr, va  = train_test_split(tv, test_size=val/(1-test), random_state=42)
    for tag, part in [("train",tr),("val",va),("test",te)]:
        print(f"[data]  {tag:5s}: {len(part):,}")
    return (tr.reset_index(drop=True),
            va.reset_index(drop=True),
            te.reset_index(drop=True))


# ─────────────────────────────────────────────────────────────
#  4. Tokenizer
# ─────────────────────────────────────────────────────────────
def get_tokenizer(model_name="openai-community/openai-gpt"):
    tok = AutoTokenizer.from_pretrained(model_name)
    # add all custom tokens first, then pad — order matters
    tok.add_special_tokens({
        "bos_token": BOS,
        "eos_token": EOS,
        "additional_special_tokens": [SEP, CODE]
    })
    tok.add_special_tokens({"pad_token": "[PAD]"})
    print(f"[data] vocab size: {len(tok):,}")
    return tok


# ─────────────────────────────────────────────────────────────
#  5. Dataset
# ─────────────────────────────────────────────────────────────
class QADataset(Dataset):
    """
    Each item: (input_ids, labels) both of length max_length-1.
    Labels are shifted right by one token — standard causal LM setup.
    Padding positions are set to -100 so loss ignores them.
    """
    def __init__(self, df, tokenizer, max_length=256):
        self.tok = tokenizer
        self.L   = max_length
        self.seqs = [make_sequence(r.title, r.body, r.answer)
                     for _, r in df.iterrows()]

    def __len__(self): return len(self.seqs)

    def __getitem__(self, i):
        enc = self.tok(self.seqs[i], max_length=self.L,
                       truncation=True, padding="max_length",
                       return_tensors="pt")
        ids    = enc["input_ids"].squeeze(0)
        inp    = ids[:-1].clone()
        lbl    = ids[1:].clone()
        lbl[lbl == self.tok.pad_token_id] = -100
        return inp, lbl


# ─────────────────────────────────────────────────────────────
#  6. DataLoader factory
# ─────────────────────────────────────────────────────────────
def build_dataloaders(data_dir, tokenizer, sample_size=10000,
                      max_length=256, batch_size=32, num_workers=0):
    df           = load_dataset(data_dir, sample_size)
    tr, va, te   = split_data(df)
    mk = lambda d, sh: DataLoader(
        QADataset(d, tokenizer, max_length),
        batch_size=batch_size, shuffle=sh,
        num_workers=4, pin_memory=True
    )
    return mk(tr, True), mk(va, False), mk(te, False)
