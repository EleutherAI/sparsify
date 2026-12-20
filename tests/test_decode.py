import pytest
import torch

from sparsify.utils import eager_decode, triton_decode
from sparsify.xformers import (
    aggregate_gradient_for_embedding_k,
    embedding_bag_k,
    xformers_embedding_bag,
)


def _compiled_ttir_blobs(kernel) -> list[str]:
    blobs: list[str] = []
    device_caches = getattr(kernel, "device_caches", None)
    if isinstance(device_caches, dict):
        for cache_entry in device_caches.values():
            cache_dict = (
                cache_entry[0] if isinstance(cache_entry, tuple) else cache_entry
            )
            for compiled in cache_dict.values():
                ttir = getattr(compiled, "asm", {}).get("ttir")
                if ttir:
                    blobs.append(ttir)
    cache = getattr(kernel, "cache", None)
    if isinstance(cache, dict):
        for dev_cache in cache.values():
            items = dev_cache.values() if isinstance(dev_cache, dict) else [dev_cache]
            for compiled in items:
                ttir = getattr(compiled, "asm", {}).get("ttir")
                if ttir:
                    blobs.append(ttir)
    return blobs


@pytest.mark.parametrize("d_in", [48, 64, 96])  # Non-power-of-2 and power-of-2
def test_decode(d_in: int):
    torch.manual_seed(0)
    batch = 4
    d_sae = 128
    k = 10

    # Fake data
    latents = torch.rand(batch, d_sae, device="cuda")
    W_dec_ref = torch.randn(d_sae, d_in, device="cuda", requires_grad=True)
    top_vals, top_idx = latents.topk(k)
    top_vals_ref = top_vals.detach().clone().requires_grad_(True)
    grad_out = torch.randn(batch, d_in, device="cuda")

    eager_res = eager_decode(top_idx, top_vals_ref, W_dec_ref.mT)
    eager_res.backward(grad_out)

    W_dec_tri = W_dec_ref.detach().clone().requires_grad_(True)
    top_vals_tri = top_vals.detach().clone().requires_grad_(True)
    triton_res = triton_decode(top_idx, top_vals_tri, W_dec_tri.mT)
    triton_res.backward(grad_out)

    torch.testing.assert_close(eager_res, triton_res)
    torch.testing.assert_close(W_dec_ref.grad, W_dec_tri.grad)
    torch.testing.assert_close(top_vals_ref.grad, top_vals_tri.grad)


def test_xformers_masked_loads_specify_zero_fill():
    """Masked vector tl.load calls must pass other=0.0 so padded lanes in
    [dim, dim_padded) are well-defined zeros before tl.sum reductions."""
    torch.manual_seed(0)
    batch, bag_size, num_latents, d_in = 8, 4, 16, 48
    indices = torch.randint(0, num_latents, (batch, bag_size), device="cuda")
    weight = torch.randn(num_latents, d_in, device="cuda", requires_grad=True)
    per_sample_weights = torch.randn(batch, bag_size, device="cuda", requires_grad=True)

    out = xformers_embedding_bag(indices, weight, per_sample_weights)
    out.sum().backward()

    for kernel in (embedding_bag_k, aggregate_gradient_for_embedding_k):
        ttir_blobs = _compiled_ttir_blobs(kernel)
        assert ttir_blobs, f"Expected compiled TTIR for {kernel.__name__}"
        for ttir in ttir_blobs:
            for line in ttir.splitlines():
                if "tt.load " in line and "tensor<" in line:
                    lhs = line.split(":", 1)[0]
                    operands = lhs.split("tt.load ", 1)[1].split(",")
                    assert len(operands) >= 3, (
                        f"Masked vector load in {kernel.__name__} is missing "
                        f"other=0.0 fallback: {line.strip()}"
                    )
