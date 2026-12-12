import copy
import random
import numpy as np
from collections import defaultdict
from torch.utils.data.sampler import Sampler


class RandomIdentitySampler(Sampler):
    """
    Randomly sample N identities, then for each identity,
    randomly sample K instances, therefore batch size is N*K.

    Args:
    - data_source (Dataset): dataset to sample from.
    - num_instances (int): number of instances per identity.
    """
    def __init__(self, data_source, num_instances=4):
        self.data_source = data_source
        self.num_instances = num_instances
        self.index_dic = defaultdict(list)
        for index, (_, pid, _) in enumerate(data_source):
            self.index_dic[pid].append(index)
        self.pids = list(self.index_dic.keys())
        self.num_identities = len(self.pids)

        # compute number of examples in an epoch
        self.length = 0
        for pid in self.pids:
            idxs = self.index_dic[pid]
            num = len(idxs)
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - num % self.num_instances

    def __iter__(self):
        list_container = []

        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = np.random.choice(idxs, size=self.num_instances, replace=True)
            random.shuffle(idxs)
            batch_idxs = []
            for idx in idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == self.num_instances:
                    list_container.append(batch_idxs)
                    batch_idxs = []

        random.shuffle(list_container)

        ret = []
        for batch_idxs in list_container:
            ret.extend(batch_idxs)

        return iter(ret)

    def __len__(self):
        return self.length


class DistributedIdentityBatches(Sampler):
    """Shard complete upstream identity-sampled batches by rank."""
    def __init__(self, sampler, batch_size, rank, world_size, seed):
        if batch_size % (world_size * sampler.num_instances):
            raise ValueError("Global batch size must divide into whole identity groups per rank")
        self.sampler = sampler
        self.batch_size = batch_size
        self.local_batch = batch_size // world_size
        self.rank = rank
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            random.seed(self.seed + self.epoch)
            np.random.seed(self.seed + self.epoch)
            indices = list(self.sampler)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
        offset = self.rank * self.local_batch
        for batch in range(len(self)):
            start = batch * self.batch_size + offset
            yield indices[start:start + self.local_batch]

    def __len__(self):
        return len(self.sampler) // self.batch_size
