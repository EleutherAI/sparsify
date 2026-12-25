import torch
from datasets import Dataset
from transformers import GPT2Config, GPT2LMHeadModel

from sparsify import SaeConfig, TrainConfig, Trainer

VOCAB_SIZE = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def make_trainer(tmp_path) -> Trainer:
    torch.manual_seed(0)
    config = GPT2Config(
        n_layer=6, n_embd=16, n_head=2, vocab_size=VOCAB_SIZE, n_positions=16
    )
    tokens = torch.randint(0, VOCAB_SIZE, (8, 16))
    return Trainer(
        TrainConfig(
            SaeConfig(expansion_factor=2, k=4),
            batch_size=4,
            optimizer="muon",
            log_to_wandb=False,
            save_dir=str(tmp_path),
        ),
        Dataset.from_dict({"input_ids": tokens.tolist()}).with_format("torch"),
        GPT2LMHeadModel(config).to(DEVICE),
    )


def test_muon_parameter_order_is_deterministic(tmp_path):
    # Every rank has to list the parameters in the same order, or Muon applies the
    # update computed for one parameter to another one
    trainer = make_trainer(tmp_path)
    params = [p for sae in trainer.saes.values() for p in sae.parameters()]

    for optimizer, expected in zip(
        trainer.optimizers,
        ([p for p in params if p.ndim >= 2], [p for p in params if p.ndim < 2]),
    ):
        actual = [p for group in optimizer.param_groups for p in group["params"]]
        assert [id(p) for p in actual] == [id(p) for p in expected]


def test_muon_resume_restores_each_parameters_momentum(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.fit()
    resumed = make_trainer(tmp_path)
    resumed.load_state(str(tmp_path / "unnamed"))

    for name, sae in trainer.saes.items():
        for (key, old), new in zip(
            sae.named_parameters(), resumed.saes[name].parameters()
        ):
            i = 0 if old.ndim >= 2 else 1
            assert torch.equal(
                resumed.optimizers[i].state[new]["exp_avg"],
                trainer.optimizers[i].state[old]["exp_avg"],
            ), f"{name}.{key} was given another parameter's momentum"
