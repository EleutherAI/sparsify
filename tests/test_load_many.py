from unittest.mock import patch

from sparsify import SaeConfig, SparseCoder

HOOKPOINTS = ["embed_tokens", "layers.0", "layers.1", "layers.10"]


def save_saes(path):
    for hookpoint in HOOKPOINTS:
        sae = SparseCoder(8, SaeConfig(num_latents=16, k=2))
        sae.save_to_disk(path / hookpoint)


def test_load_many_local_pattern(tmp_path):
    save_saes(tmp_path)

    assert list(SparseCoder.load_many(str(tmp_path), local=True)) == HOOKPOINTS

    # The pattern is matched against hookpoint names, not "<hookpoint>/*" paths
    saes = SparseCoder.load_many(str(tmp_path), local=True, pattern="layers.1*")
    assert list(saes) == ["layers.1", "layers.10"]


def test_load_many_hub_pattern(tmp_path):
    save_saes(tmp_path)

    with patch(
        "sparsify.sparse_coder.snapshot_download", return_value=str(tmp_path)
    ) as download:
        saes = SparseCoder.load_many("org/repo", pattern="layers.1*")

    # The Hub still gets a file pattern so only the matching folders download
    download.assert_called_once_with("org/repo", allow_patterns="layers.1*/*")
    assert list(saes) == ["layers.1", "layers.10"]
