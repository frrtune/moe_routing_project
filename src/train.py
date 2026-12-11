"""Обучение MoE LM: python -m src.train --top_k 1 --seed 0"""

import argparse
import csv
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import torch

from src.data import eval_batches, load_data, random_batch
from src.model import ModelConfig, MoETransformer
from src.routing import TopKRouter


def balance_loss(logits, top_k):
    """Switch-style load-balancing loss: E * sum_i f_i * P_i (минимум 1 при равномерной нагрузке).

    f_i -- доля назначений токенов эксперту i (недифференцируема),
    P_i -- средняя вероятность gate для эксперта i (градиент идёт через неё).
    """
    n = logits.size(-1)
    probs = logits.reshape(-1, n).softmax(dim=-1)
    ids = probs.topk(top_k, dim=-1).indices
    f = torch.zeros(n, device=logits.device).scatter_add_(
        0, ids.flatten(), torch.ones(ids.numel(), device=logits.device)) / ids.numel()
    return n * (f.detach() * probs.mean(dim=0)).sum()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def evaluate(model, ids, batch_size, seq_len, device):
    """Средний loss по токенам и доля выборов каждого эксперта по слоям."""
    model.eval()
    loads = [torch.zeros(model.config.n_experts) for _ in model.blocks]

    def hook(layer):
        def fn(gate, inputs, logits):
            chosen = logits.topk(model.config.top_k, dim=-1).indices.flatten()
            loads[layer] += torch.bincount(chosen.cpu(), minlength=model.config.n_experts)
        return fn

    handles = [b.moe.router.gate.register_forward_hook(hook(i))
               for i, b in enumerate(model.blocks)]
    total, count = 0.0, 0
    for x, y in eval_batches(ids, batch_size, seq_len):
        _, loss = model(x.to(device), y.to(device))
        total += loss.item() * y.numel()
        count += y.numel()
    for h in handles:
        h.remove()
    model.train()
    return total / count, [(l / l.sum()).tolist() for l in loads]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--top_k", type=int, choices=(1, 2), required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seq_len", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--warmup_steps", type=int, default=20,
                   help="шаги, исключаемые из среднего step time")
    p.add_argument("--aux_coef", type=float, default=0.0,
                   help="вес load-balancing loss (0 -- без балансировки)")
    p.add_argument("--out_dir", default="results")
    args = p.parse_args()
    if args.steps <= args.warmup_steps:
        p.error("--steps должно быть больше --warmup_steps")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = ModelConfig(top_k=args.top_k)
    if args.seq_len > config.max_seq_len:
        p.error("--seq_len больше max_seq_len")

    train_ids, val_ids = load_data(config.vocab_size)
    model = MoETransformer(config, router_factory=TopKRouter).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    # Отдельный генератор: батчи одинаковы для Top-1 и Top-2 при одном seed.
    batches = torch.Generator().manual_seed(args.seed)

    expert_params = sum(x.numel() for x in model.blocks[0].moe.experts[0].parameters())
    gate_params = sum(x.numel() for x in model.blocks[0].moe.router.gate.parameters())
    total_params = sum(x.numel() for x in model.parameters())
    all_experts = expert_params * config.n_experts * config.n_layers
    # На один токен: всё вне экспертов (вкл. gate и embedding-таблицы) + k экспертов в слое.
    active_expert = expert_params * args.top_k * config.n_layers

    aux_terms = []
    if args.aux_coef > 0:
        def collect(gate, inputs, logits):
            if gate.training:
                aux_terms.append(balance_loss(logits, args.top_k))
        for b in model.blocks:
            b.moe.router.gate.register_forward_hook(collect)

    run = f"top{args.top_k}_seed{args.seed}"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    history, step_times, train_time = [], [], 0.0
    for step in range(1, args.steps + 1):
        x, y = random_batch(train_ids, args.batch_size, args.seq_len, batches)
        x, y = x.to(device), y.to(device)
        sync(device)
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        aux_terms.clear()
        _, loss = model(x, y)  # loss -- кросс-энтропия
        total = loss
        if aux_terms:
            aux = torch.stack(aux_terms).mean()
            total = loss + args.aux_coef * aux
        total.backward()
        optimizer.step()
        sync(device)
        elapsed = time.perf_counter() - start
        train_time += elapsed
        if step > args.warmup_steps:
            step_times.append(elapsed)

        if step % args.eval_every == 0 or step == args.steps:
            val_loss, loads = evaluate(model, val_ids, args.batch_size, args.seq_len, device)
            history.append({"step": step, "train_time_s": train_time,
                            "train_loss": loss.item(), "val_loss": val_loss})
            print(f"{run} step {step} train {loss.item():.4f} val {val_loss:.4f}", flush=True)

    times = torch.tensor(step_times, dtype=torch.float64)
    summary = {
        "top_k": args.top_k, "seed": args.seed, "steps": args.steps,
        "val_loss": history[-1]["val_loss"],
        "step_time_ms": times.mean().item() * 1000,
        "step_time_median_ms": times.median().item() * 1000,
        "train_time_s": train_time,
        "total_params": total_params,
        "active_params": total_params - all_experts + active_expert,
        "active_expert_params": active_expert,
        "gate_params_per_layer": gate_params,
        "aux_coef": args.aux_coef,
        # средняя по слоям максимальная доля токенов у одного эксперта (1/n_experts -- идеал)
        "max_expert_share": sum(max(l) for l in loads) / len(loads),
    }
    for name, rows in ((f"{run}_history.csv", history), (f"{run}_summary.csv", [summary])):
        with (out / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    meta = {
        "args": vars(args), "model": asdict(config), "expert_load": loads,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "platform": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "threads": torch.get_num_threads(),
    }
    (out / f"{run}_config.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
