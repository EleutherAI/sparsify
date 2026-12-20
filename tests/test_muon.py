from unittest.mock import patch

import pytest
import torch
from torch import nn

from sparsify.muon import Muon


def test_muon_2d_linear_step_reduces_loss():
    torch.manual_seed(0)
    layer = nn.Linear(8, 4, bias=False)
    opt = Muon(layer.parameters(), lr=1e-2, ddp=False)
    x = torch.randn(16, 8)
    target = torch.randn(16, 4)

    initial_loss = nn.functional.mse_loss(layer(x), target).item()
    for _ in range(5):
        opt.zero_grad()
        loss = nn.functional.mse_loss(layer(x), target)
        loss.backward()
        opt.step()

    final_loss = nn.functional.mse_loss(layer(x), target).item()
    assert final_loss < initial_loss


def test_muon_4d_conv_parameter_single_process():
    torch.manual_seed(0)
    conv = nn.Conv2d(4, 8, kernel_size=3, bias=False)
    before = conv.weight.detach().clone()
    opt = Muon(conv.parameters(), lr=1e-2, ddp=False)

    out = conv(torch.randn(2, 4, 5, 5))
    out.pow(2).mean().backward()
    opt.step()

    assert torch.isfinite(conv.weight).all()
    assert not torch.equal(conv.weight, before)


def test_muon_skips_none_grad_without_weight_decay():
    p_active = nn.Parameter(torch.ones(4, 4))
    p_unused = nn.Parameter(torch.ones(4, 4))
    opt = Muon([p_active, p_unused], lr=0.1, weight_decay=0.5, ddp=False)

    p_active.pow(2).sum().backward()
    assert p_unused.grad is None

    opt.step()

    assert not torch.equal(p_active, torch.ones(4, 4))
    assert torch.equal(p_unused, torch.ones(4, 4))


def test_muon_ddp_accepts_generator_params_in_deterministic_order():
    p_large = nn.Parameter(torch.randn(8, 8))
    p_small = nn.Parameter(torch.randn(4, 4))

    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.get_world_size", return_value=2),
    ):
        opt = Muon((p for p in [p_large, p_small]), lr=1e-2, ddp=True)

        assert len(opt.param_groups) == 2
        group_sizes = [g["params"][0].numel() for g in opt.param_groups]
        assert group_sizes == sorted([p_small.numel(), p_large.numel()])

        with pytest.raises(ValueError, match="empty parameter list"):
            Muon(iter([]), lr=1e-2, ddp=True)


def test_muon_step_supports_closure():
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(4, 4))
    before = p.detach().clone()
    opt = Muon([p], lr=1e-2, ddp=False)

    def closure():
        opt.zero_grad()
        loss = p.pow(2).sum()
        loss.backward()
        return loss

    returned = opt.step(closure)
    assert returned is not None
    assert torch.isfinite(returned)
    assert not torch.equal(p, before)
