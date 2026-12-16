"""The infinite, resumable training sampler.

``InfiniteSampler`` turns the finite sharded training set into an
endless, deterministic stream of flat indices:

* the stream is partitioned across the distributed ranks: rank ``r``
  starts at ``start_idx + r`` and strides by ``num_replicas``, so the
  ranks never see the same sample and together consume the stream in
  order (the global position is therefore just ``start_idx``, which the
  training loop tracks in its training state - that one integer is the
  complete resumable sampler state);
* every epoch (one pass over the dataset) gets a fresh shuffle seeded
  by ``(seed, epoch)`` - the shuffled order is a pure function of the
  seed and the epoch index, so a resumed run reproduces the exact
  stream it left off on;
* ``shuffle=False`` yields the identity order (deterministic debug
  mode).

All randomness flows through ``np.random.RandomState(seed)`` per epoch
- the global RNG is never touched, so the sampler cannot perturb the
training-step RNG (noise / timestep draws) and vice versa.
"""

import warnings

import numpy as np
import torch

__all__ = ["InfiniteSampler"]


class InfiniteSampler(torch.utils.data.Sampler):
    """Yields dataset indices forever, rank-strided and epoch-shuffled.

    Args:
        dataset: the dataset to sample from (only its length is used).
        rank: this process's rank in ``[0, num_replicas)``.
        num_replicas: number of consuming processes (the world size).
        shuffle: reshuffle the order every epoch (default True).
        seed: base seed of the per-epoch shuffles.
        start_idx: the GLOBAL stream position to resume from (rank ``r``
            consequently starts at ``start_idx + r``). The training loop
            passes its saved ``cur_sample`` here so a resumed run
            continues the exact sample stream.
    """

    def __init__(self, dataset, rank=0, num_replicas=1, shuffle=True, seed=0, start_idx=0):
        assert len(dataset) > 0
        assert num_replicas > 0
        assert 0 <= rank < num_replicas
        warnings.filterwarnings('ignore', '`data_source` argument is not used and will be removed')
        super().__init__(dataset)
        self.dataset_size = len(dataset)
        self.start_idx = start_idx + rank
        self.stride = num_replicas
        self.shuffle = shuffle
        self.seed = seed

    def __iter__(self):
        idx = self.start_idx
        epoch = None
        while True:
            if epoch != idx // self.dataset_size:
                epoch = idx // self.dataset_size
                order = np.arange(self.dataset_size)
                if self.shuffle:
                    np.random.RandomState(hash((self.seed, epoch)) % (1 << 31)).shuffle(order)
            yield int(order[idx % self.dataset_size])
            idx += self.stride
