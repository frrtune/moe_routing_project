
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 512
    n_experts: int = 4
    top_k: int = 1
    max_seq_len: int = 128
    dropout: float = 0.1


class Expert(nn.Module):
    """Feed-forward network used as an MoE expert."""

    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class MockRouter(nn.Module):
    """
    Temporary router for testing the model.

    Always selects the first top_k experts.
    Replace with the real router from routing.py.
    """

    def __init__(self, d_model, experts, top_k):
        super().__init__()
        self.experts = experts
        self.top_k = top_k

    def forward(self, x):
        outputs = [
            self.experts[i](x)
            for i in range(self.top_k)
        ]
        return torch.stack(outputs, dim=0).mean(dim=0)


class MoELayer(nn.Module):
    """Mixture of Experts feed-forward layer."""

    def __init__(self, config, router_factory=None):
        super().__init__()

        self.experts = nn.ModuleList([
            Expert(
                config.d_model,
                config.d_ff,
                config.dropout,
            )
            for _ in range(config.n_experts)
        ])

        if router_factory is None:
            self.router = MockRouter(
                config.d_model,
                self.experts,
                config.top_k,
            )
        else:
            self.router = router_factory(
                config.d_model,
                self.experts,
                config.top_k,
            )

    def forward(self, x):
        return self.router(x)


class TransformerBlock(nn.Module):
    """Causal self-attention followed by an MoE layer."""

    def __init__(self, config, router_factory=None):
        super().__init__()

        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=config.d_model,
            num_heads=config.n_heads,
            dropout=config.dropout,
            batch_first=True,
        )

        self.ln2 = nn.LayerNorm(config.d_model)

        self.moe = MoELayer(
            config,
            router_factory=router_factory,
        )

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        residual = x
        h = self.ln1(x)

        attn_out, _ = self.attn(
            h, h, h,
            need_weights=False,
            is_causal=True,
            attn_mask=torch.ones(
                h.size(1),
                h.size(1),
                device=h.device,
                dtype=torch.bool,
            ).triu(1),
        )

        x = residual + self.dropout(attn_out)

        x = x + self.moe(self.ln2(x))

        return x


class MoETransformer(nn.Module):
    """Small causal Transformer language model with MoE."""

    def __init__(self, config, router_factory=None):
        super().__init__()

        if config.top_k not in (1, 2):
            raise ValueError("top_k must be 1 or 2")

        if config.n_experts < config.top_k:
            raise ValueError(
                "n_experts must be >= top_k"
            )

        if config.d_model % config.n_heads != 0:
            raise ValueError(
                "d_model must be divisible by n_heads"
            )

        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.d_model,
        )

        self.position_embedding = nn.Embedding(
            config.max_seq_len,
            config.d_model,
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(
                config,
                router_factory=router_factory,
            )
            for _ in range(config.n_layers)
        ])

        self.ln_final = nn.LayerNorm(config.d_model)

        self.lm_head = nn.Linear(
            config.d_model,
            config.vocab_size,
            bias=False,
        )

    def forward(self, input_ids, targets=None):
        batch_size, seq_len = input_ids.shape

        if seq_len > self.config.max_seq_len:
            raise ValueError(
                "Sequence exceeds max_seq_len"
            )

        positions = torch.arange(
            seq_len,
            device=input_ids.device,
        )

        x = (
            self.token_embedding(input_ids)
            + self.position_embedding(positions)
        )

        for block in self.blocks:
            x = block(x)

        x = self.ln_final(x)
        logits = self.lm_head(x)

        if targets is None:
            return logits

        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )

        return logits, loss

