import data.transforms as T
from torch.utils.data import DataLoader
from data.datasets import Market1501, CUHK03, DukeMTMCreID, MSMT17
from data.dataset_loader import ImageDataset, PartImageDataset
from data.samplers import DistributedIdentityBatches, RandomIdentitySampler


__factory = {
    'market1501': Market1501,
    'cuhk03': CUHK03,
    'dukemtmcreid': DukeMTMCreID,
    'msmt17': MSMT17,
}


def get_names():
    return list(__factory.keys())


def build_dataset(config):
    if config.DATA.DATASET not in __factory.keys():
        raise KeyError("Invalid dataset, got '{}', but expected to be one of {}".format(name, __factory.keys()))

    print("Initializing dataset {}".format(config.DATA.DATASET))
    dataset = __factory[config.DATA.DATASET](root=config.DATA.ROOT, split_id=config.DATA.SPLIT_ID,
                                             cuhk03_labeled=config.DATA.CUHK03_LABELED, 
                                             cuhk03_classic_split=config.DATA.CUHK03_CLASSIC_SPLIT)

    return dataset


def build_transforms(config):
    transform_train = T.Compose([
        T.RandomCroping(config.DATA.HEIGHT, config.DATA.WIDTH, p=config.AUG.RC_PROB),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        T.RandomErasing(probability = config.AUG.RE_PROB)
    ])

    transform_test = T.Compose([
        T.Resize((config.DATA.HEIGHT, config.DATA.WIDTH)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    return transform_train, transform_test


def build_dataloader(config, rank=0, world_size=1):
    dataset = build_dataset(config)
    transform_train, transform_test = build_transforms(config)

    if config.MODEL.NAME == "iaunet" and not config.EVAL_MODE:
        if not config.DATA.PART_MASK_ROOT:
            raise ValueError("IAUnet training requires --part-mask-root")
        train_data = PartImageDataset(dataset.train, transform_train, config.DATA.ROOT,
                                      config.DATA.PART_MASK_ROOT)
    else:
        train_data = ImageDataset(dataset.train, transform=transform_train)
    sampler = RandomIdentitySampler(dataset.train, num_instances=config.DATA.NUM_INSTANCES)
    workers = config.DATA.NUM_WORKERS
    if world_size > 1:
        batches = DistributedIdentityBatches(
            sampler, config.DATA.TRAIN_BATCH, rank, world_size, config.SEED)
        trainloader = DataLoader(train_data, batch_sampler=batches, num_workers=workers,
                                 pin_memory=True, multiprocessing_context="spawn" if workers else None)
    else:
        trainloader = DataLoader(train_data, sampler=sampler, batch_size=config.DATA.TRAIN_BATCH,
                                 num_workers=workers, pin_memory=True, drop_last=True)
    if rank != 0:
        return trainloader, None, None, dataset.num_train_pids
    queryloader = DataLoader(ImageDataset(dataset.query, transform=transform_test),
                             batch_size=config.DATA.TEST_BATCH, num_workers=config.DATA.NUM_WORKERS,
                             pin_memory=True, drop_last=False, shuffle=False)

    galleryloader = DataLoader(ImageDataset(dataset.gallery, transform=transform_test),
                               batch_size=config.DATA.TEST_BATCH, num_workers=config.DATA.NUM_WORKERS,
                               pin_memory=True, drop_last=False, shuffle=False)

    return trainloader, queryloader, galleryloader, dataset.num_train_pids
