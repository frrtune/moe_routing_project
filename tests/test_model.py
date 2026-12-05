
import torch
import pytest

from src.model import ModelConfig, MoETransformer


@pytest.mark.parametrize("top_k", [1, 2])
def test_forward_shape(top_k):
    config = ModelConfig(
        vocab_size=100,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        n_experts=4,
        top_k=top_k,
        max_seq_len=16,
        dropout=0.0,
    )

    model = MoETransformer(config)

    input_ids = torch.randint(0, 100, (2, 8))
    logits = model(input_ids)

    assert logits.shape == (2, 8, 100)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("top_k", [1, 2])
def test_backward(top_k):
    config = ModelConfig(
        vocab_size=100,
        d_model=32,
        n_heads=4,
        n_layers=1,
        d_ff=64,
        n_experts=4,
        top_k=top_k,
        max_seq_len=16,
        dropout=0.0,
    )

    model = MoETransformer(config)

    inputs = torch.randint(0, 100, (2, 8))
    targets = torch.randint(0, 100, (2, 8))

    logits, loss = model(inputs, targets)

    assert torch.isfinite(loss)

    loss.backward()

    assert model.token_embedding.weight.grad is not None
    assert torch.isfinite(
        model.token_embedding.weight.grad
    ).all()


def test_training_step():
    config = ModelConfig(
        vocab_size=100,
        d_model=32,
        n_heads=4,
        n_layers=1,
        d_ff=64,
        max_seq_len=16,
        dropout=0.0,
    )

    model = MoETransformer(config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )

    inputs = torch.randint(0, 100, (2, 8))
    targets = torch.randint(0, 100, (2, 8))

    optimizer.zero_grad()

    _, loss = model(inputs, targets)

    loss.backward()
    optimizer.step()

    assert torch.isfinite(loss)


def test_invalid_top_k():
    config = ModelConfig(top_k=3)

    with pytest.raises(ValueError):
        MoETransformer(config)

