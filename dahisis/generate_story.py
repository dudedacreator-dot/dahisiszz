"""
generate_story.py

Usage:
    python3 generate_story.py --dir /path/to/project --genre olay --length 1200
    python3 generate_story.py --dir /path/to/project --genre durum --length 800 --temperature 0.7 --top-k 15
"""
import argparse
import pickle
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict

from train import DAHISISBiLSTM, WordTokenizer, SEQ_LEN

# ------------------------------------------------
# 0. DEFAULTS
# ------------------------------------------------
TEMPERATURE = 0.7
TOP_K       = 15
BATCH_AHEAD = 32
TRIGRAM_BLOCK = True

# Repetition penalty divisor: logits of recently-seen tokens are DIVIDED
# by this value (>1.0 = stronger penalty). Your attempt multiplied by 0.8,
# which is equivalent — but dividing by >1 is the standard formulation and
# easier to reason about. 1.3 means a token seen once recently loses ~23%
# of its logit weight.
REPETITION_PENALTY = 1.3
REPETITION_WINDOW  = 10   # how many recent tokens to penalize (your value)

# ------------------------------------------------
# 1. SEEDS
# ------------------------------------------------
SEEDS = {
    "olay": [
        "kapı aniden açıldı ve içeri girdi",
        "hiç beklemediği bir anda her şey değişti",
        "o gün yollar kesişti ve artık geri dönüş yoktu",
    ],
    "durum": [
        "her sabah aynı rutinle başlıyordu gün",
        "pencereden dışarı bakarken düşüncelere daldı",
        "o an için söylenecek fazla bir şey yoktu",
    ],
}

def build_seed(genre: str) -> str:
    return str(np.random.choice(SEEDS.get(genre.lower().strip(), ["bir zamanlar"])))

# ------------------------------------------------
# 2. LOAD
# ------------------------------------------------
def load_model_and_tokenizer(project_dir: Path):
    model_path = project_dir / "model.pt"
    tok_path   = project_dir / "tokenizer.pkl"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not tok_path.exists():
        raise FileNotFoundError(f"Tokenizer not found: {tok_path}")

    print("Loading tokenizer…")
    tok = WordTokenizer.load(tok_path)

    print("Loading model…")
    checkpoint = torch.load(model_path, map_location="cpu")
    model = DAHISISBiLSTM(
        vocab_size = checkpoint["vocab_size"],
        embed_dim  = checkpoint["embed_dim"],
        lstm_units = checkpoint["lstm_units"],
        seq_len    = checkpoint["seq_len"],
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    print("✅ Loaded.\n")
    return model, tok

# ------------------------------------------------
# 3. N-GRAM BLOCKING  (now also owns the repetition penalty)
# ------------------------------------------------
class NgramBlocker:
    """
    Two-layer repetition suppression applied directly to raw logits:

    Layer 1 — repetition penalty (your idea, fixed):
      Tokens seen in the last REPETITION_WINDOW steps have their logit
      divided by REPETITION_PENALTY for each occurrence. Applied first,
      before temperature, so the penalty scale is temperature-independent.

    Layer 2 — trigram hard block:
      Any token that would complete a trigram already seen anywhere in the
      full history is set to -inf. This kills exact loops regardless of
      how likely the model thinks they are.

    Layer 3 — frequency penalty on a wider window:
      Catches near-repeats that aren't exact trigrams.
    """
    def __init__(
        self,
        trigram_block:      bool  = True,
        freq_penalty:       float = 0.8,
        freq_window:        int   = 50,
        repetition_penalty: float = REPETITION_PENALTY,
        repetition_window:  int   = REPETITION_WINDOW,
    ):
        self.trigram_block      = trigram_block
        self.freq_penalty       = freq_penalty
        self.freq_window        = freq_window
        self.repetition_penalty = repetition_penalty
        self.repetition_window  = repetition_window
        self.history:           list[int]                    = []
        self.seen_trigrams:     set[tuple[int, int, int]]    = set()

    def update(self, token_id: int):
        if len(self.history) >= 2:
            self.seen_trigrams.add((self.history[-2], self.history[-1], token_id))
        self.history.append(token_id)

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        """
        logits: (vocab_size,) raw pre-softmax tensor — modified in place on a clone.
        All three penalty layers run here, in order, before temperature scaling.
        """
        logits = logits.clone()

        # ── Layer 1: repetition penalty on short recent window ────────────
        # This is what you were trying to add. The fix: it lives HERE inside
        # apply(), so it receives and returns logits cleanly, with no missing
        # parameters. Positive logits are divided (weakened); negative logits
        # are multiplied (also weakened — standard HuggingFace formulation).
        recent_window = self.history[-self.repetition_window:]
        recent_counts: dict[int, int] = defaultdict(int)
        for tok in recent_window:
            recent_counts[tok] += 1

        for tok_id, count in recent_counts.items():
            if tok_id < logits.size(0):
                for _ in range(count):
                    if logits[tok_id] > 0:
                        logits[tok_id] /= self.repetition_penalty
                    else:
                        logits[tok_id] *= self.repetition_penalty

        # ── Layer 2: trigram hard block ───────────────────────────────────
        if self.trigram_block and len(self.history) >= 2:
            t1, t2 = self.history[-2], self.history[-1]
            for candidate in range(logits.size(0)):
                if (t1, t2, candidate) in self.seen_trigrams:
                    logits[candidate] = float("-inf")

        # ── Layer 3: frequency penalty on wider window ────────────────────
        recent_wide = self.history[-self.freq_window:]
        wide_counts: dict[int, int] = defaultdict(int)
        for tok in recent_wide:
            wide_counts[tok] += 1

        for tok_id, count in wide_counts.items():
            if count > 1 and tok_id < logits.size(0):
                logits[tok_id] *= (self.freq_penalty ** (count - 1))

        return logits

# ------------------------------------------------
# 4. SAMPLING
# ------------------------------------------------
def sample_token(logits: torch.Tensor, temperature: float, top_k: int) -> int:
    """
    logits are already penalty-adjusted by NgramBlocker.apply() before
    this function is called — no extra parameters needed here.
    """
    logits = logits / max(temperature, 1e-8)

    if 0 < top_k < logits.size(-1):
        values, _ = torch.topk(logits, top_k)
        threshold  = values[-1]
        logits     = logits.masked_fill(logits < threshold, float("-inf"))

    probs = F.softmax(logits, dim=-1)

    if torch.isnan(probs).any() or probs.sum() == 0:
        probs = torch.ones_like(probs) / probs.size(0)

    return int(torch.multinomial(probs, num_samples=1).item())

# ------------------------------------------------
# 5. GENERATION
# ------------------------------------------------
@torch.no_grad()
def generate_story(
    model,
    tokenizer,
    genre,
    target_chars,
    seq_len            = SEQ_LEN,
    temperature        = TEMPERATURE,
    top_k              = TOP_K,
    batch_ahead        = BATCH_AHEAD,
    device             = torch.device("cpu"),
) -> str:
    model.to(device)

    seed          = build_seed(genre)
    text          = seed
    token_history = tokenizer.encode(seed)
    blocker       = NgramBlocker(
        trigram_block      = TRIGRAM_BLOCK,
        freq_penalty       = 0.8,
        freq_window        = 50,
        repetition_penalty = REPETITION_PENALTY,
        repetition_window  = REPETITION_WINDOW,
    )

    for tok_id in token_history:
        blocker.update(tok_id)

    print(f'Seed: "{seed}"')
    print(f"Generating (~{target_chars} chars) …\n")

    while len(text) < target_chars:
        batch_inputs = torch.zeros((batch_ahead, seq_len), dtype=torch.long)
        current_hist = list(token_history)

        for i in range(batch_ahead):
            window  = current_hist[-seq_len:]
            pad_len = seq_len - len(window)
            padded  = [0] * pad_len + window
            batch_inputs[i] = torch.tensor(padded, dtype=torch.long)
            current_hist.append(0)

        all_logits = model(batch_inputs.to(device))   # (batch_ahead, vocab_size)

        for i in range(batch_ahead):
            # ✅ blocked_logits is now actually passed to sample_token
            blocked_logits = blocker.apply(all_logits[i].cpu())
            next_id        = sample_token(blocked_logits, temperature, top_k)
            next_word      = tokenizer.id2word.get(next_id, "")

            token_history.append(next_id)
            blocker.update(next_id)

            if not next_word or next_word in ("<OOV>", "<PAD>", ""):
                continue

            text += " " + next_word

            if len(text) >= target_chars:
                break

    return text.strip()

# ------------------------------------------------
# 6. MAIN
# ------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir",         required=True)
    parser.add_argument("--genre",       required=True, choices=["olay", "durum"])
    parser.add_argument("--length",      required=True, type=int)
    parser.add_argument("--temperature", default=TEMPERATURE, type=float)
    parser.add_argument("--top-k",       default=TOP_K,       type=int)
    parser.add_argument("--batch-ahead", default=BATCH_AHEAD, type=int)
    parser.add_argument("--cpu",         action="store_true")
    args = parser.parse_args()

    device = torch.device("cpu") if args.cpu else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )
    print(f"Inference device: {device}\n")

    project_path = Path(args.dir)
    model, tok   = load_model_and_tokenizer(project_path)

    story = generate_story(
        model, tok,
        genre        = args.genre,
        target_chars = args.length,
        temperature  = args.temperature,
        top_k        = args.top_k,
        batch_ahead  = args.batch_ahead,
        device       = device,
    )

    print("\n✅ Story generated ✅\n")
    print(story)