import sys
import types

import pytest
import torch
from datasets import Dataset
from transformers import GPT2Config, GPT2LMHeadModel

from sparsify import SaeConfig, TrainConfig, Trainer

VOCAB_SIZE = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def make_model() -> GPT2LMHeadModel:
    torch.manual_seed(0)
    config = GPT2Config(
        n_layer=1,
        n_embd=16,
        n_head=2,
        vocab_size=VOCAB_SIZE,
        n_positions=32,
    )
    return GPT2LMHeadModel(config).to(DEVICE)


def make_dataset(num_seqs: int = 32, seq_len: int = 32) -> Dataset:
    torch.manual_seed(0)
    tokens = torch.randint(0, VOCAB_SIZE, (num_seqs, seq_len))
    return Dataset.from_dict({"input_ids": tokens.tolist()}).with_format("torch")


class FakeWandb(types.ModuleType):
    """Minimal stand-in for `wandb` that records what the trainer logs."""

    def __init__(self):
        super().__init__("wandb")
        self.logs: dict[int, dict] = {}

    def init(self, *args, **kwargs):
        pass

    def log(self, info, step=None):
        self.logs[step] = dict(info)


def logged_metrics(tmp_path, monkeypatch, **kwargs) -> dict[int, dict]:
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)

    cfg = TrainConfig(
        SaeConfig(expansion_factor=2, k=4),
        batch_size=4,
        log_to_wandb=True,
        save_dir=str(tmp_path),
        layers=[0],
        lr=1e-3,
        **kwargs,
    )
    Trainer(cfg, make_dataset(), make_model()).fit()
    return fake.logs


@pytest.mark.parametrize("grad_acc_steps", [1, 2])
def test_wandb_log_frequency_does_not_rescale_metrics(
    tmp_path, monkeypatch, grad_acc_steps
):
    # Logging less often must not change the values that are logged. The running
    # averages are reset after every optimizer step, so each logged value covers one
    # step; it used to be divided by `wandb_log_frequency` as well, which made e.g.
    # the logged FVU `wandb_log_frequency` times too small.
    every_step = logged_metrics(
        tmp_path / "a",
        monkeypatch,
        grad_acc_steps=grad_acc_steps,
        wandb_log_frequency=1,
    )
    every_fourth = logged_metrics(
        tmp_path / "b",
        monkeypatch,
        grad_acc_steps=grad_acc_steps,
        wandb_log_frequency=4,
    )

    assert every_fourth, "nothing was logged; test would be vacuous"
    assert set(every_fourth) < set(every_step)

    for step, info in every_fourth.items():
        fvu = info["fvu/h.0"]
        expected = every_step[step]["fvu/h.0"]
        assert expected > 0
        assert fvu == pytest.approx(expected, rel=1e-4), (
            f"step {step}: logged FVU {fvu:.4f} with wandb_log_frequency=4, "
            f"but {expected:.4f} with wandb_log_frequency=1"
        )
