import socket
from queue import Empty

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from datasets import Dataset
from torch.nn.parallel import DistributedDataParallel
from transformers import GPT2Config, GPT2Model

import sparsify.sparse_coder as sparse_coder
import sparsify.trainer as trainer_module
from sparsify import SaeConfig, TrainConfig, Trainer
from sparsify.utils import eager_decode

WORLD_SIZE = 2
BATCH_SIZE = 4
SEQ_LEN = 16
NUM_BATCHES = 3
VOCAB_SIZE = 64


def worker(rank: int, port: int, distribute_modules: bool, save_dir: str, queue):
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=WORLD_SIZE,
    )
    # Everything here is on the CPU. The trainer pins each replica to the GPU of
    # its rank, and the Triton decoder only takes GPU tensors.
    sparse_coder.decoder_impl = eager_decode
    trainer_module.DDP = lambda sae, device_ids: DistributedDataParallel(sae)

    torch.manual_seed(0)
    model = GPT2Model(
        GPT2Config(
            n_layer=2, n_embd=16, n_head=2, vocab_size=VOCAB_SIZE, n_positions=SEQ_LEN
        )
    )
    # Each rank gets its own shard of the data, as in `sparsify.__main__`
    torch.manual_seed(rank)
    tokens = torch.randint(0, VOCAB_SIZE, (NUM_BATCHES * BATCH_SIZE, SEQ_LEN))
    dataset = Dataset.from_dict({"input_ids": tokens.tolist()}).with_format("torch")

    cfg = TrainConfig(
        # One active latent per token, and more latents than tokens in the whole
        # run, so some latents are certain never to fire
        SaeConfig(num_latents=1024, k=1),
        batch_size=BATCH_SIZE,
        distribute_modules=distribute_modules,
        log_to_wandb=False,
        save_dir=save_dir,
        layers=[0, 1],
        lr=1e-3,
    )
    trainer = Trainer(cfg, dataset, model)
    trainer.fit()

    queue.put(
        {name: c.max().item() for name, c in trainer.num_tokens_since_fired.items()}
    )
    dist.destroy_process_group()


@pytest.mark.parametrize("distribute_modules", [False, True])
def test_dead_latent_counter_counts_tokens_of_all_ranks(tmp_path, distribute_modules):
    """A latent that never fires must have been counted for every token its sparse
    coder was trained on, which in both distributed modes is the tokens of all
    ranks. See issue #119. Runs two CPU processes with the gloo backend.
    """
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=worker,
            args=(rank, port, distribute_modules, str(tmp_path), queue),
        )
        for rank in range(WORLD_SIZE)
    ]
    for p in procs:
        p.start()

    results = []
    while len(results) < len(procs):
        try:
            results.append(queue.get(timeout=5))
        except Empty:
            # Don't wait for a result from a worker that has crashed
            assert all(p.exitcode in (None, 0) for p in procs)

    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0

    counts = {}
    for result in results:
        for name, count in result.items():
            counts.setdefault(name, []).append(count)

    # DDP keeps a replica of both sparse coders on each rank; with
    # `distribute_modules` each rank owns one of them
    assert set(counts) == {"h.0", "h.1"}
    world_tokens = WORLD_SIZE * NUM_BATCHES * BATCH_SIZE * SEQ_LEN
    for name, per_rank in counts.items():
        assert len(per_rank) == (1 if distribute_modules else WORLD_SIZE)
        assert per_rank == [world_tokens] * len(per_rank), name
