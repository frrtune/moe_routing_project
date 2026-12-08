"""WikiText-2 для next-token prediction (пословный словарь, строится только по train)."""

import urllib.request
from collections import Counter
from pathlib import Path

import torch

# Фиксированное зеркало WikiText-2 из официального репозитория pytorch/examples.
URL = ("https://raw.githubusercontent.com/pytorch/examples/main/"
       "word_language_model/data/wikitext-2/{}.txt")
UNK = "<unk>"
EOS = "<eos>"


def read_words(split, data_dir="data"):
    path = Path(data_dir) / f"{split}.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL.format(split), tmp)
        tmp.replace(path)
    words = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            words.extend(line.split())
            words.append(EOS)
    return words


def build_vocab(words, vocab_size):
    counts = Counter(w for w in words if w not in (UNK, EOS))
    itos = [UNK, EOS] + [w for w, _ in counts.most_common(vocab_size - 2)]
    return {w: i for i, w in enumerate(itos)}


def encode(words, vocab):
    unk = vocab[UNK]
    return torch.tensor([vocab.get(w, unk) for w in words], dtype=torch.long)


def load_data(vocab_size, data_dir="data"):
    """Стандартное разбиение WikiText-2: train / valid."""
    train_words = read_words("train", data_dir)
    vocab = build_vocab(train_words, vocab_size)
    return encode(train_words, vocab), encode(read_words("valid", data_dir), vocab)


def random_batch(ids, batch_size, seq_len, generator):
    starts = torch.randint(len(ids) - seq_len - 1, (batch_size,), generator=generator)
    x = torch.stack([ids[s:s + seq_len] for s in starts.tolist()])
    y = torch.stack([ids[s + 1:s + seq_len + 1] for s in starts.tolist()])
    return x, y


def eval_batches(ids, batch_size, seq_len):
    """Непересекающиеся окна по всей валидации (неполный хвост отбрасывается)."""
    n = (len(ids) - 1) // seq_len
    x = ids[: n * seq_len].view(n, seq_len)
    y = ids[1 : n * seq_len + 1].view(n, seq_len)
    for i in range(0, n, batch_size):
        yield x[i:i + batch_size], y[i:i + batch_size]
