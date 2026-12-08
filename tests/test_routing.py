import pytest
import torch
import torch.nn as nn

from src.model import ModelConfig, MoETransformer
from src.routing import TopKRouter


class RecordingExpert(nn.Module):
    """A distinct basis vector makes each expert's weight visible in the output."""

    def __init__(self, vector):
        super().__init__()
        self.vector = nn.Parameter(vector)
        self.calls = 0
        self.token_count = 0
        self.batches = []

    def forward(self, tokens):
        self.calls += 1
        self.token_count += len(tokens)
        self.batches.append(tokens.detach().clone())
        return self.vector.expand_as(tokens)


def routing_case(top_k):
    experts = nn.ModuleList(RecordingExpert(row) for row in torch.eye(4))
    router = TopKRouter(4, experts, top_k).double()
    with torch.no_grad():
        router.gate.weight.zero_()
        router.gate.weight[0, 0] = 1
        router.gate.weight[1, 1] = 1
        router.gate.bias.copy_(torch.tensor([0, 0, 0, -10]))

    x = torch.tensor(
        [[[3, 1, 0, 0], [1, 3, 0, 0]], [[2, -1, 0, 0], [-1, 2, 0, 0]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    return router, x


@pytest.mark.parametrize("top_k", [1, 2])
def test_sparse_dispatch_and_weights(top_k):
    router, x = routing_case(top_k)
    output = router(x)
    assert output.shape == x.shape
    assert output.dtype == x.dtype
    assert output.device == x.device
    assert torch.isfinite(output).all()

    tokens = x.detach().reshape(-1, 4)
    # The four logits are x[0], x[1], 0 and -10 for each token.
    assignments = [[0, 1], [1, 0], [0, 2], [1, 2]]
    expected = torch.zeros_like(tokens)
    for i, pair in enumerate(assignments):
        chosen = pair[:top_k]
        logits = torch.tensor([*tokens[i, :2].tolist(), 0, -10], dtype=x.dtype)
        if top_k == 1:
            expected[i, chosen] = logits.softmax(0)[chosen]
        else:
            expected[i, chosen] = logits[chosen].softmax(0)

    torch.testing.assert_close(output, expected.reshape_as(x))
    if top_k == 2:
        torch.testing.assert_close(output.sum(-1), torch.ones_like(x[..., 0]))

    assert sum(e.token_count for e in router.experts) == len(tokens) * top_k
    for expert_id, expert in enumerate(router.experts):
        assigned = [i for i, pair in enumerate(assignments) if expert_id in pair[:top_k]]
        assert expert.calls == int(bool(assigned))
        assert expert.token_count == len(assigned)
        if assigned:
            assert sorted(expert.batches[0].tolist()) == sorted(tokens[assigned].tolist())


@pytest.mark.parametrize("top_k", [1, 2])
def test_routing_gradients(top_k):
    router, x = routing_case(top_k)
    # Unequal coefficients keep the loss sensitive to both Top-2 weights.
    (router(x) * x.new_tensor([1, 2, 4, 8])).sum().backward()

    gradients = [x.grad, router.gate.weight.grad, router.gate.bias.grad]
    for expert in router.experts:
        if expert.calls:
            gradients.append(expert.vector.grad)
        else:
            assert expert.vector.grad is None
    for grad in gradients:
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert grad.abs().sum() > 0


@pytest.mark.parametrize("top_k", [-1, 0, 3, 1.5, True])
def test_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        TopKRouter(4, nn.ModuleList([nn.Identity()] * 3), top_k)


@pytest.mark.parametrize("n_experts, top_k", [(0, 1), (1, 2)])
def test_too_few_experts(n_experts, top_k):
    with pytest.raises(ValueError, match="experts"):
        TopKRouter(4, nn.ModuleList([nn.Identity()] * n_experts), top_k)


@pytest.mark.parametrize("top_k", [1, 2])
def test_transformer_router_factory(top_k):
    config = ModelConfig(
        vocab_size=11, d_model=8, n_heads=2, n_layers=1,
        d_ff=16, n_experts=3, top_k=top_k, max_seq_len=4, dropout=0.0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = MoETransformer(config, router_factory=TopKRouter)
    inputs = torch.tensor([[1, 2, 3]])
    logits, loss = model(inputs, targets=inputs + 1)
    assert logits.shape == (1, 3, config.vocab_size)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(loss)
    loss.backward()
    moe = model.blocks[0].moe
    assert moe.router.experts is moe.experts
    grad = moe.router.gate.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
