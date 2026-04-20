"""
train.py
Local training template for DAHİSİS.

✅ "UNLEASHED V5" — Bias & Repetition Fix
- Higher dropout to prevent the model memorizing stopword distributions
- Label smoothing on the loss to stop overconfident "bir/bu/ve" predictions
- Increased LSTM capacity to learn content words, not just function words
- Gradient clipping tightened
"""
import os
import csv
import time
import pickle
import logging
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset, WeightedRandomSampler
from torch.amp import GradScaler, autocast

logging.basicConfig(level=logging.WARNING)

# ------------------------------------------------
# 0. CONFIG
# ------------------------------------------------
SEQ_LEN           = 40
BATCH_SIZE        = 128    # Smaller batch → noisier gradients → less mode collapse
EMBED_DIM         = 128    # Wider embedding so content words get more expressive space
LSTM_UNITS        = 256    # More capacity to model diverse vocabulary
EPOCHS            = 50
LEARNING_RATE     = 5e-3   # Slightly lower — more stable with higher capacity model
NUM_WORKERS       = 4
PIN_MEMORY        = True

# Raised from 5000 — more samples per story = better coverage of rare words
MAX_SEQ_PER_STORY = 8000

# ------------------------------------------------
# 1. DEVICE SETUP
# ------------------------------------------------
def setup_device() -> torch.device:
    print("--- Setting up PyTorch device ---")

    if torch.cuda.is_available():
        device = torch.device("cuda")
        props  = torch.cuda.get_device_properties(0)
        print(f"✅ CUDA GPU found: {props.name}")
        print(f"   VRAM: {props.total_memory / 1024**3:.1f} GB")
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")
        print("[!] No CUDA GPU found. Training on CPU.")

    print(f"   Active device: {device}\n")
    return device

# ------------------------------------------------
# 2. TOKENIZER
# ------------------------------------------------
class WordTokenizer:
    PAD_ID = 0
    OOV_ID = 1

    def __init__(self, min_freq: int = 1):
        """
        min_freq: words appearing fewer than this many times across the
        entire corpus are mapped to <OOV>. This trims the long tail of
        typos and hapax legomena, which reduces vocab size and forces the
        model to generalize rather than memorizing rare surface forms.
        """
        self.min_freq = min_freq
        self.word2id: dict[str, int] = {"<PAD>": 0, "<OOV>": 1}
        self.id2word: dict[int, str] = {0: "", 1: "<OOV>"}

    def fit(self, texts: list[str]):
        counts = Counter()
        for text in texts:
            counts.update(text.lower().split())

        for word, count in counts.most_common():
            if count < self.min_freq:
                break   # most_common() is descending — everything after is rarer
            if word not in self.word2id:
                idx = len(self.word2id)
                self.word2id[word] = idx
                self.id2word[idx]  = word

    def encode(self, text: str) -> list[int]:
        return [self.word2id.get(w, self.OOV_ID) for w in text.lower().split()]

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.id2word.get(i, "") for i in ids).strip()

    @property
    def vocab_size(self) -> int:
        return len(self.word2id)

    def save(self, path: Path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "WordTokenizer":
        with open(path, "rb") as f:
            return pickle.load(f)

# ------------------------------------------------
# 3. DATA LOADING
# ------------------------------------------------
def load_specs(project_dir: Path) -> list[dict]:
    path = project_dir / "stories.csv"
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=','))

def load_story_text(path: Path) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()

def build_corpus_info(project_dir: Path, specs: list[dict]) -> list[dict]:
    stories_path = project_dir / "stories"
    raw          = []

    print("--- Loading stories ---")
    for row in specs:
        tag   = row["tag"].strip()
        genre = row["genre"].strip().lower()
        try:
            read_len = float(row["len"].strip())
        except ValueError:
            read_len = 1.0

        full_path = stories_path / f"{tag}.txt"
        if not full_path.exists():
            print(f"  [!] Not found, skipping: {tag}.txt")
            continue

        raw.append({
            "path":     full_path,
            "tag":      tag,
            "genre":    genre,
            "read_len": max(read_len, 0.1),
        })

    if not raw:
        return []

    lengths      = [r["read_len"] for r in raw]
    min_l, max_l = min(lengths), max(lengths)
    span         = max_l - min_l if max_l != min_l else 1.0
    GENRE_MULT   = {"olay": 1.2, "durum": 1.0}
    corpus_info  = []

    for r in raw:
        norm_weight  = 0.5 + (r["read_len"] - min_l) / span
        final_weight = norm_weight * GENRE_MULT.get(r["genre"], 1.0)
        text         = load_story_text(r["path"])

        corpus_info.append({
            "text":   text,
            "weight": final_weight,
            "tag":    r["tag"],
            "genre":  r["genre"],
        })
        print(f"  ✓ {r['tag']:40s}  genre={r['genre']:6s}  "
              f"len={r['read_len']:5.1f}min  weight={final_weight:.3f}")

    print(f"✅ Loaded {len(corpus_info)} stories.\n")
    return corpus_info

# ------------------------------------------------
# 4. DATASET
# ------------------------------------------------
class StoryDataset(Dataset):
    def __init__(self, token_list, seq_len, max_seq_per_story):
        self.samples: list[tuple[list[int], int]] = []
        for i in range(len(token_list) - seq_len):
            x = token_list[i : i + seq_len]
            y = token_list[i + seq_len]
            self.samples.append((x, y))
            if len(self.samples) >= max_seq_per_story:
                break

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        return (
            torch.tensor(x, dtype=torch.long),
            torch.tensor(y, dtype=torch.long),
        )

# ------------------------------------------------
# 5. MODEL
# ------------------------------------------------
class DAHISISBiLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, lstm_units, seq_len):
        super().__init__()
        self.seq_len = seq_len

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # ✅ Higher dropout than V4 (0.1 → 0.4) to stop the model lazily
        # routing everything through high-frequency tokens.
        self.embed_dropout = nn.Dropout(0.4)

        self.bilstm1 = nn.LSTM(
            input_size  = embed_dim,
            hidden_size = lstm_units,
            batch_first = True,
            bidirectional = True,
        )
        self.bilstm2 = nn.LSTM(
            input_size  = lstm_units * 2,
            hidden_size = lstm_units,
            batch_first = True,
            bidirectional = True,
        )

        # ✅ Separate dropout layers so we can tune each independently
        self.dropout1 = nn.Dropout(0.4)
        self.dropout2 = nn.Dropout(0.3)

        self.fc = nn.Linear(lstm_units * 2, vocab_size)

    def forward(self, x):
        emb  = self.embed_dropout(self.embedding(x))
        out1, _ = self.bilstm1(emb)
        out1    = self.dropout1(out1)
        out2, _ = self.bilstm2(out1)
        final   = self.dropout2(out2[:, -1, :])
        return self.fc(final)

# ------------------------------------------------
# 6. TRAINING LOOP
# ------------------------------------------------
def train_model(model, dataloader, device, epochs, lr):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # ✅ Label smoothing (0.1): instead of training toward a one-hot target,
    # the model is nudged toward spreading 10% of its probability mass across
    # all other tokens. This directly penalizes overconfident predictions on
    # "bir", "bu", "ve" and forces it to model the full distribution.
    criterion = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)

    use_amp   = device.type == "cuda"
    scaler    = GradScaler("cuda", enabled=use_amp)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, verbose=True
    )

    print(f"--- Training for {epochs} epoch(s) on {device} ---")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = epoch_correct = epoch_total = 0
        t0 = time.time()

        for batch_x, batch_y in dataloader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast("cuda", enabled=use_amp):
                logits = model(batch_x)
                loss   = criterion(logits, batch_y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            # ✅ Tighter clip (1.0 → 0.5) — keeps LSTM gradients well-behaved
            # without killing learning signal
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss    += loss.item() * batch_x.size(0)
            epoch_correct += (logits.argmax(-1) == batch_y).sum().item()
            epoch_total   += batch_x.size(0)

        avg_loss = epoch_loss / epoch_total
        accuracy = epoch_correct / epoch_total
        scheduler.step(avg_loss)

        print(f"  Epoch {epoch:02d}/{epochs}  "
              f"loss={avg_loss:.4f}  acc={accuracy:.4f}  "
              f"time={time.time()-t0:.1f}s")

    print("✅ Training complete.\n")
    return model

# ------------------------------------------------
# 7. MAIN
# ------------------------------------------------
def train(project_dir: str):
    total_start  = time.time()
    project_path = Path(project_dir)
    device       = setup_device()

    specs       = load_specs(project_path)
    corpus_info = build_corpus_info(project_path, specs)
    if not corpus_info:
        print("[!] No valid stories found.")
        return

    print("--- Fitting tokenizer ---")
    tok = WordTokenizer(min_freq=1)
    tok.fit([info["text"] for info in corpus_info])
    print(f"✅ Vocabulary size: {tok.vocab_size}")
    tok.save(project_path / "tokenizer.pkl")
    print("✅ Tokenizer saved.\n")

    print("--- Building datasets ---")
    all_datasets: list[StoryDataset] = []
    all_weights:  list[float]        = []

    for info in corpus_info:
        tokens = tok.encode(info["text"])
        ds     = StoryDataset(tokens, SEQ_LEN, MAX_SEQ_PER_STORY)
        if len(ds) == 0:
            continue
        all_datasets.append(ds)
        all_weights.extend([info["weight"]] * len(ds))

    if not all_datasets:
        print("[!] No training sequences generated.")
        return

    from torch.utils.data import ConcatDataset
    combined_ds = ConcatDataset(all_datasets)
    print(f"✅ Total samples: {len(combined_ds):,}\n")

    sampler = WeightedRandomSampler(
        weights     = torch.tensor(all_weights, dtype=torch.float),
        num_samples = len(combined_ds),
        replacement = True,
    )
    dataloader = DataLoader(
        combined_ds,
        batch_size         = BATCH_SIZE,
        sampler            = sampler,
        num_workers        = NUM_WORKERS,
        pin_memory         = PIN_MEMORY and device.type == "cuda",
        drop_last          = True,
        persistent_workers = NUM_WORKERS > 0,
    )

    model = DAHISISBiLSTM(
        vocab_size = tok.vocab_size,
        embed_dim  = EMBED_DIM,
        lstm_units = LSTM_UNITS,
        seq_len    = SEQ_LEN,
    )
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(model)
    print(f"Trainable parameters: {total_params:,}\n")

    model = train_model(model, dataloader, device, EPOCHS, LEARNING_RATE)

    print("--- Saving ---")
    save_path = project_path / "model.pt"
    torch.save({
        "model_state": model.state_dict(),
        "vocab_size":  tok.vocab_size,
        "embed_dim":   EMBED_DIM,
        "lstm_units":  LSTM_UNITS,
        "seq_len":     SEQ_LEN,
    }, save_path)
    print(f"✅ Model saved: {save_path}")

    elapsed = time.time() - total_start
    print(f"\n✅✅✅ All done! — {elapsed:.1f}s ({elapsed/60:.2f} min)")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    args = parser.parse_args()
    train(args.dir)