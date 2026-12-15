import math
import time
from pathlib import Path

import torch

from .data import CharTokenizer, get_batch, load_text
from .model import GPT, GPTConfig

DATA_PATH = "data/input.txt"
CHECKPOINT_PATH = "checkpoints/model.pt"
BATCH_SIZE = 64
BLOCK_SIZE = 256
MAX_ITERS = 5000
EVAL_INTERVAL = 250
EVAL_ITERS = 100
LEARNING_RATE = 3e-4
SEED = 1337

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def estimate_loss(model, train_data, val_data):
    model.eval()
    out = {}
    for name, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(EVAL_ITERS)
        for i in range(EVAL_ITERS):
            x, y = get_batch(data, BLOCK_SIZE, BATCH_SIZE, DEVICE)
            _, loss = model(x, y)
            losses[i] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def train(max_iters: int = MAX_ITERS):
    torch.manual_seed(SEED)

    text = load_text(DATA_PATH)
    tok = CharTokenizer.from_text(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"{len(text):,} caractères, vocabulaire de {tok.vocab_size} tokens")
    print(f"perte d'un modèle qui ne sait rien : ln({tok.vocab_size}) = {math.log(tok.vocab_size):.2f}")

    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=BLOCK_SIZE)
    model = GPT(cfg).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{n_params / 1e6:.1f} M paramètres, sur {DEVICE}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    t0 = time.time()
    for step in range(max_iters + 1):
        if step % EVAL_INTERVAL == 0 or step == max_iters:
            losses = estimate_loss(model, train_data, val_data)
            print(
                f"pas {step:5d} | train {losses['train']:.3f} | val {losses['val']:.3f} "
                f"({losses['val'] / math.log(2):.2f} bits/car.) | {time.time() - t0:.0f}s"
            )
        if step == max_iters:
            break

        x, y = get_batch(train_data, BLOCK_SIZE, BATCH_SIZE, DEVICE)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    Path(CHECKPOINT_PATH).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "config": cfg.__dict__, "chars": tok.chars},
        CHECKPOINT_PATH,
    )
    print(f"modèle sauvegardé dans {CHECKPOINT_PATH}\n")
    print(sample(model, tok, prompt="\n", max_new_tokens=500))


def sample(model, tok, prompt: str, max_new_tokens: int, temperature: float = 1.0, top_k=None):
    model.eval()
    idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=DEVICE)
    out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k)
    return tok.decode(out[0].tolist())


def generate(prompt: str, max_new_tokens: int, temperature: float, top_k: int | None):
    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    tok = CharTokenizer(ckpt["chars"])
    model = GPT(GPTConfig(**ckpt["config"])).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    unknown = set(prompt) - set(tok.chars)
    if unknown:
        raise SystemExit(f"caractères absents du vocabulaire : {unknown}")
    print(sample(model, tok, prompt, max_new_tokens, temperature, top_k))
