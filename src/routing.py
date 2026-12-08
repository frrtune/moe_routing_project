import torch
import torch.nn as nn


class TopKRouter(nn.Module):
    """Route each token to one or two experts and combine their outputs."""

    def __init__(self, d_model, experts, top_k):
        super().__init__()
        if type(top_k) is not int or top_k not in (1, 2):
            raise ValueError("top_k must be 1 or 2")
        if len(experts) < top_k:
            raise ValueError("number of experts must be >= top_k")

        self.experts = experts
        self.top_k = top_k
        self.gate = nn.Linear(d_model, len(experts))

    def forward(self, x):
        tokens = x.reshape(-1, x.size(-1))
        probabilities = self.gate(tokens).softmax(dim=-1)
        weights, expert_ids = torch.topk(probabilities, self.top_k, dim=-1)
        if self.top_k == 2:
            weights = weights / weights.sum(dim=-1, keepdim=True)

        output = torch.zeros_like(tokens)
        for expert_id, expert in enumerate(self.experts):
            token_ids, slots = torch.where(expert_ids == expert_id)
            if token_ids.numel() == 0:
                continue

            expert_output = expert(tokens[token_ids])
            weighted = expert_output * weights[token_ids, slots].unsqueeze(-1)
            output.index_add_(0, token_ids, weighted.to(output.dtype))

        return output.reshape_as(x)
