import pytest
import torch

import sparsify.sparse_coder as sparse_coder
from sparsify import SparseCoder, SparseCoderConfig
from sparsify.utils import eager_decode


@pytest.mark.parametrize("multi_topk", [False, True])
def test_forward_returns_the_top_k_reconstruction(multi_topk, monkeypatch):
    """``multi_topk`` adds a loss term computed from the top ``4 * k`` latents. The
    reconstruction, activations and indices returned by ``forward`` must still be
    those of the top ``k`` latents, the ones ``fvu`` is computed from.
    """
    monkeypatch.setattr(sparse_coder, "decoder_impl", eager_decode)
    torch.manual_seed(0)

    k = 4
    sae = SparseCoder(
        16, SparseCoderConfig(num_latents=128, k=k, multi_topk=multi_topk)
    )
    x = torch.randn(32, 16)

    out = sae(x)
    top_acts, top_indices, _ = sae.encode(x)

    assert out.latent_acts.shape == (32, k)
    torch.testing.assert_close(out.latent_acts, top_acts)
    assert torch.equal(out.latent_indices, top_indices)
    torch.testing.assert_close(out.sae_out, sae.decode(top_acts, top_indices))

    # The reported FVU is the FVU of the returned reconstruction
    fvu = (out.sae_out - x).pow(2).sum() / (x - x.mean(0)).pow(2).sum()
    torch.testing.assert_close(out.fvu, fvu)
