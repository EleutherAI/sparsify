import inspect

import numpy as np

from sparsify.data import MemmapDataset, chunk_and_tokenize


def _make_memmap_dataset(
    tmp_path, num_rows: int = 10, ctx_len: int = 4
) -> MemmapDataset:
    path = tmp_path / "tokens.bin"
    arr = np.arange(num_rows * ctx_len, dtype=np.uint16).reshape(num_rows, ctx_len)
    arr.tofile(path)
    return MemmapDataset(str(path), ctx_len=ctx_len)


def test_memmap_dataset_select_preserves_positive_step(tmp_path):
    ds = _make_memmap_dataset(tmp_path, num_rows=10, ctx_len=4)
    selected = ds.select(range(1, 9, 2))

    assert len(selected) == 4
    for i, orig_idx in enumerate([1, 3, 5, 7]):
        assert selected[i]["input_ids"].tolist() == ds[orig_idx]["input_ids"].tolist()


def test_memmap_dataset_select_preserves_negative_step(tmp_path):
    ds = _make_memmap_dataset(tmp_path, num_rows=6, ctx_len=4)
    selected = ds.select(range(4, -1, -2))

    assert len(selected) == 3
    for i, orig_idx in enumerate([4, 2, 0]):
        assert selected[i]["input_ids"].tolist() == ds[orig_idx]["input_ids"].tolist()


def test_memmap_dataset_select_contiguous_range(tmp_path):
    ds = _make_memmap_dataset(tmp_path, num_rows=6, ctx_len=4)
    selected = ds.select(range(2, 5))

    assert len(selected) == 3
    for i, orig_idx in enumerate([2, 3, 4]):
        assert selected[i]["input_ids"].tolist() == ds[orig_idx]["input_ids"].tolist()


def test_chunk_and_tokenize_default_num_proc_at_least_one():
    sig = inspect.signature(chunk_and_tokenize)
    default_num_proc = sig.parameters["num_proc"].default
    assert default_num_proc >= 1
