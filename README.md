# MSDS25022 — Assignment 4
## Domain-Specific Transformer for Question Answering

**Author:** Abdul Aleem  
**Roll Number:** MSDS25022

---

## Project Structure

```
Abdul_MSDS25022_04/
├── MSDS25022_04_task1.py       # All-in-one script (train / test / eval modes)
├── MSDS25022_04_allCode.py     # Same — required by submission rules
├── model.py                    # MiniTransformer architecture
├── data_utils.py               # Data loading, cleaning, tokenization, DataLoader
├── train.py                    # Training script
├── test.py                     # Test set evaluation
├── test_eval.py                # Interactive answer generation
├── requirements.txt
├── README.md
├── weights/                    # Saved model checkpoints (see Google Drive link below)
└── graphs/                     # Training plots (loss, perplexity, BLEU)
```

---

## Setup

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt')"
```

---

## Dataset

Place the three CSV files in a folder (e.g. `./data/`):
```
data/
├── Questions.csv
├── Answers.csv
└── Tags.csv
```
**Do not modify the CSVs.** They are loaded with `encoding="latin1"` as provided.

---

## Training

```bash
python train.py \
    --data_dir    ./data \
    --weights_dir ./weights \
    --graphs_dir  ./graphs \
    --sample_size 10000 \
    --epochs      20 \
    --batch_size  32 \
    --lr          3e-4
```

Key arguments:

| Argument | Default | Description |
|---|---|---|
| `--data_dir` | `./data` | Folder with CSV files |
| `--sample_size` | 10000 | Number of QA pairs to use |
| `--epochs` | 20 | Max training epochs |
| `--batch_size` | 32 | Batch size |
| `--lr` | 3e-4 | Learning rate |
| `--patience` | 4 | Early stopping patience |
| `--d_model` | 256 | Embedding dimension |
| `--n_layers` | 4 | Number of decoder blocks |

---

## Testing

```bash
python test.py \
    --data_dir    ./data \
    --weights_dir ./weights
```

Outputs: **Loss**, **Perplexity**, **BLEU** on the held-out test set.

---

## Interactive Answer Generation

```bash
# Top-p (nucleus) sampling — recommended
python test_eval.py --weights_dir ./weights --mode top_p --top_p 0.92

# Top-k sampling
python test_eval.py --weights_dir ./weights --mode top_k --top_k 50

# Greedy
python test_eval.py --weights_dir ./weights --mode greedy
```

Once running, enter a question title and body when prompted. Type `quit` to exit.

---

## All-in-one Script

```bash
# Train
python MSDS25022_04_task1.py --mode train --data_dir ./data

# Test
python MSDS25022_04_task1.py --mode test  --data_dir ./data

# Interactive eval
python MSDS25022_04_task1.py --mode eval  --data_dir ./data
```

---

## Model Weights

Weights are uploaded to Google Drive (too large to submit directly):  
**https://drive.google.com/drive/folders/1YV_37TUT336DhFhfMgi2BAzO2lfu1B0y?usp=sharing**

Download `best_model.pt` and place it in `./weights/`.

---

## Notes

- The model is a decoder-only Transformer (~8M parameters) trained from scratch.
- Training uses AdamW + CosineAnnealingLR + EarlyStopping.
- Special tokens `<Abdul_MSDS25022>` / `</Abdul_MSDS25022>` mark sequence boundaries.
- BLEU is computed at the token level using corpus-BLEU with smoothing.
