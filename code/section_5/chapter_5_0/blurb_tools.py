# Chapter 5.0: blurb_tools.py, the loader and the sampler for every Section 5 script
# Put it next to train_blurb.py (Quest 4.4) and run things from your project folder,
# the one with artifacts/model.pt and artifacts/tokenizer.json.

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

try:
    import train_blurb as tb  # Quest 4.4: the Blurb class, CONTEXT_SIZE, title_case
except ModuleNotFoundError:  # running from the book's repository: use Quest 4.4's folder
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "section_4" / "chapter_4_4"))
    import train_blurb as tb


def load_blurb(folder: str = "artifacts") -> tuple[tb.Blurb, Tokenizer]:
    """Rebuild Blurb from the checkpoint Quest 4.4 saved, plus its tokenizer."""
    checkpoint = torch.load(f"{folder}/model.pt", map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    model = tb.Blurb(checkpoint["vocab_size"], cfg["embed_dim"], cfg["num_heads"],
                     cfg["num_layers"], cfg["block_size"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()  # dropout off: we are generating, not training
    tokenizer = Tokenizer.from_file(f"{folder}/tokenizer.json")
    return model, tokenizer


def pick(logits: torch.Tensor, temperature: float = 1.0, top_k: int = 0,
         top_p: float = 1.0, generator: torch.Generator | None = None) -> int:
    """Choose the next token ID from one row of logits."""
    if temperature == 0:
        return logits.argmax().item()  # greedy: always the favourite
    logits = logits / temperature
    if top_k > 0:  # keep only the k best scores
        kth_best = logits.topk(top_k).values[-1]
        logits = logits.masked_fill(logits < kth_best, float("-inf"))
    if top_p < 1.0:  # keep the smallest group of tokens whose probability adds up to top_p
        sorted_logits, order = logits.sort(descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        before = probs.cumsum(dim=-1) - probs  # probability of everything ranked above
        sorted_logits[before > top_p] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(0, order, sorted_logits)
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1, generator=generator).item()


@torch.no_grad()
def generate(model: tb.Blurb, tokenizer: Tokenizer, name: str = "", start: str = "",
             temperature: float = 0.8, top_k: int = 0, top_p: float = 1.0,
             seed: int | None = None, max_tokens: int = 120) -> str:
    """Write one game. Give a name to choose it yourself, and start to begin its blurb."""
    bos, sep, eos = (tokenizer.token_to_id(t) for t in ["<BOS>", "<SEP>", "<EOS>"])
    ids = [bos] + tokenizer.encode(name).ids
    if name:  # the name is done: close it and (maybe) begin the description
        ids += [sep] + tokenizer.encode(start).ids
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    logits, kv = model(torch.tensor([ids]))
    for _ in range(max_tokens):
        if len(ids) >= tb.CONTEXT_SIZE:  # no position embedding past this point
            break
        next_id = pick(logits[0, -1], temperature, top_k, top_p, generator)
        if next_id == eos:
            break
        ids.append(next_id)
        logits, kv = model(torch.tensor([[next_id]]), past_kv=kv)  # KV cache: one new token
    if sep not in ids:
        return tb.title_case(tokenizer.decode(ids[1:])) + " | (no description)"
    cut = ids.index(sep)
    return f"{tb.title_case(tokenizer.decode(ids[1:cut]))} | {tokenizer.decode(ids[cut + 1:]).strip()}"


if __name__ == "__main__":
    model, tokenizer = load_blurb()
    print(generate(model, tokenizer, seed=1))
