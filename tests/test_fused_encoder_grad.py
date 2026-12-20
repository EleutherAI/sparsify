import pytest
import torch
import torch.nn.functional as F

import sparsify.fused_encoder as fused_encoder_module
import sparsify.sparse_coder as sparse_coder
from sparsify import SparseCoder, SparseCoderConfig
from sparsify.fused_encoder import EncoderOutput, fused_encoder
from sparsify.utils import eager_decode


def autograd_encoder(input, weight, bias, k, activation):
    """The encoder written with ordinary differentiable operations."""
    preacts = F.relu(F.linear(input, weight, bias))

    if activation == "topk":
        values, indices = preacts.topk(k, dim=-1, sorted=False)
    else:
        values, indices = preacts.unflatten(-1, (k, -1)).max(dim=-1)
        indices = indices + torch.arange(
            0, preacts.shape[1], preacts.shape[1] // k, device=preacts.device
        )

    return EncoderOutput(values, indices, preacts)


@pytest.mark.parametrize("activation", ["topk", "groupmax"])
@pytest.mark.parametrize("bias_shift", [0.0, -3.0])
@pytest.mark.parametrize("depends_on", ["values", "preacts", "both"])
def test_fused_encoder_matches_autograd(
    activation, bias_shift, depends_on, monkeypatch
):
    """The fused backward pass must agree with autograd for a loss that depends on
    the selected values, on the full pre-activations, or on both. With
    ``bias_shift=-3`` most rows have fewer than k positive pre-activations, so
    some of the selected values are zeros that the ReLU passes no gradient to.
    """
    # Make the dense part of the backward pass take several blocks
    monkeypatch.setattr(fused_encoder_module, "PREACTS_GRAD_BLOCK", 5)

    torch.manual_seed(0)
    N, D, M, k = 16, 8, 24, 4

    x = torch.randn(N, D, requires_grad=True)
    W = torch.randn(M, D, requires_grad=True)
    b = (torch.randn(M) + bias_shift).requires_grad_()
    values_coef = torch.randn(N, k)
    preacts_coef = torch.randn(N, M)

    def grads(encoder):
        values, indices, preacts = encoder(x, W, b, k, activation)
        loss = x.new_zeros(())
        if depends_on != "preacts":
            loss = loss + (values * values_coef).sum()
        if depends_on != "values":
            loss = loss + (preacts * preacts_coef).sum()
        return torch.autograd.grad(loss, [x, W, b])

    for fused, expected in zip(grads(fused_encoder), grads(autograd_encoder)):
        torch.testing.assert_close(fused, expected)


@pytest.mark.parametrize("term", ["fvu", "auxk_loss", "multi_topk_fvu"])
def test_loss_terms_train_the_encoder(term, monkeypatch):
    """AuxK and Multi-TopK pick their latents from ``pre_acts``, so their gradient
    reaches the encoder through that output and not through the top-k values.
    """
    monkeypatch.setattr(sparse_coder, "decoder_impl", eager_decode)

    x = torch.randn(64, 16, generator=torch.Generator().manual_seed(1))
    dead_mask = torch.zeros(128, dtype=torch.bool)
    dead_mask[:32] = True

    def grads(encoder):
        monkeypatch.setattr(sparse_coder, "fused_encoder", encoder)
        torch.manual_seed(0)
        sae = SparseCoder(16, SparseCoderConfig(num_latents=128, k=4, multi_topk=True))
        out = sae(x, dead_mask=dead_mask)
        return torch.autograd.grad(
            getattr(out, term), [sae.encoder.weight, sae.encoder.bias]
        )

    for fused, expected in zip(grads(fused_encoder), grads(autograd_encoder)):
        assert expected.abs().max() > 0
        torch.testing.assert_close(fused, expected)
