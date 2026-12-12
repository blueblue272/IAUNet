import os
import sys
import time
import datetime
import argparse
import os.path as osp
import numpy as np

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.distributed.nn.functional import all_gather
from torch.nn.parallel import DistributedDataParallel

from configs.default import get_config
from data import build_dataloader
from models import build_model
from models.iau_blocks import part_loss
from losses import build_losses
from tools.eval_blocks import distance_blocks, evaluate_blocks
from tools.utils import AverageMeter, Logger, save_checkpoint, set_seed


def parse_option():
    parser = argparse.ArgumentParser(description='Train image-based re-id model')
    parser.add_argument('--cfg', type=str, required=True, metavar="FILE", help='path to config file')
    # Datasets
    parser.add_argument('--root', type=str, help="your root path to data directory")
    parser.add_argument('--part-mask-root', type=str, help='IAUnet training mask directory')
    parser.add_argument('--dataset', type=str, help="market1501, cuhk03, dukemtmcreid, msmt17")
    # Miscs
    parser.add_argument('--output', type=str, help="your output path to save model and logs")
    parser.add_argument('--resume', type=str, metavar='PATH')
    parser.add_argument('--eval', action='store_true', help="evaluation only")
    parser.add_argument('--tag', type=str, help='tag for log file')
    parser.add_argument('--gpu', default='0', type=str, help='gpu device ids for CUDA_VISIBLE_DEVICES')

    args, unparsed = parser.parse_known_args()
    config = get_config(args)

    return config


def main(config):
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if distributed:
        if config.EVAL_MODE:
            raise ValueError("Use the single-process entry point for evaluation only")
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
        rank, world_size = dist.get_rank(), dist.get_world_size()
    else:
        os.environ['CUDA_VISIBLE_DEVICES'] = config.GPU
        rank, world_size = 0, 1

    if rank != 0:
        sys.stdout = open(os.devnull, "w")
    elif not config.EVAL_MODE:
        sys.stdout = Logger(osp.join(config.OUTPUT, 'log_train.txt'))
    else:
        sys.stdout = Logger(osp.join(config.OUTPUT, 'log_test.txt'))
    print("==========\nConfig:{}\n==========".format(config))
    print("Currently using GPU {}".format(config.GPU))
    if distributed:
        print(f"DDP world size: {world_size}, global batch: {config.DATA.TRAIN_BATCH}, "
              f"local batch: {config.DATA.TRAIN_BATCH // world_size}", flush=True)
    # Set random seed
    set_seed(config.SEED)

    # Build dataloader
    trainloader, queryloader, galleryloader, num_classes = build_dataloader(config, rank, world_size)
    # Build model
    model, classifier = build_model(config, num_classes)
    model.cuda()
    classifier.cuda()
    # Build classification and pairwise loss
    criterion_cla, criterion_pair = build_losses(config)
    # Build optimizer
    parameters = list(model.parameters()) + list(classifier.parameters())
    if config.TRAIN.OPTIMIZER.NAME == 'adam':
        optimizer = optim.Adam(parameters, lr=config.TRAIN.OPTIMIZER.LR, 
                               weight_decay=config.TRAIN.OPTIMIZER.WEIGHT_DECAY)
    elif config.TRAIN.OPTIMIZER.NAME == 'adamw':
        optimizer = optim.AdamW(parameters, lr=config.TRAIN.OPTIMIZER.LR, 
                               weight_decay=config.TRAIN.OPTIMIZER.WEIGHT_DECAY)
    elif config.TRAIN.OPTIMIZER.NAME == 'sgd':
        optimizer = optim.SGD(parameters, lr=config.TRAIN.OPTIMIZER.LR, momentum=0.9, 
                              weight_decay=config.TRAIN.OPTIMIZER.WEIGHT_DECAY, nesterov=True)
    else:
        raise KeyError("Unknown optimizer: {}".format(config.TRAIN.OPTIMIZER.NAME))
    # Build lr_scheduler
    scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=config.TRAIN.LR_SCHEDULER.STEPSIZE, 
                                         gamma=config.TRAIN.LR_SCHEDULER.DECAY_RATE)

    start_epoch = config.TRAIN.START_EPOCH
    if config.MODEL.RESUME:
        print("Loading checkpoint from '{}'".format(config.MODEL.RESUME))
        checkpoint = torch.load(config.MODEL.RESUME, map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['state_dict'])
        start_epoch = checkpoint['epoch']

    if distributed:
        model = DistributedDataParallel(model, device_ids=[local_rank])
        classifier = DistributedDataParallel(classifier, device_ids=[local_rank])
    else:
        model = nn.DataParallel(model)
        classifier = nn.DataParallel(classifier)

    if config.EVAL_MODE:
        print("Evaluate only")
        test(model, queryloader, galleryloader, config.TEST.DISTANCE)
        return

    start_time = time.time()
    train_time = 0
    best_rank1 = -np.inf
    best_epoch = 0
    print("==> Start training")
    for epoch in range(start_epoch, config.TRAIN.MAX_EPOCH):
        if distributed:
            trainloader.batch_sampler.set_epoch(epoch)
        start_train_time = time.time()
        train(epoch, model, classifier, criterion_cla, criterion_pair, optimizer, trainloader)
        train_time += round(time.time() - start_train_time)        
        
        should_eval = ((epoch + 1) > config.TEST.START_EVAL and config.TEST.EVAL_STEP > 0
                       and (epoch + 1) % config.TEST.EVAL_STEP == 0
                       or (epoch + 1) == config.TRAIN.MAX_EPOCH)
        if should_eval and rank == 0:
            print("==> Test")
            eval_model = model.module if distributed else model
            rank1 = test(eval_model, queryloader, galleryloader, config.TEST.DISTANCE)
            is_best = rank1 > best_rank1
            if is_best:
                best_rank1 = rank1
                best_epoch = epoch + 1

            state_dict = model.module.state_dict()
            save_checkpoint({
                'state_dict': state_dict,
                'rank1': rank1,
                'epoch': epoch,
            }, is_best, osp.join(config.OUTPUT, 'checkpoint_ep' + str(epoch+1) + '.pth.tar'))
        if should_eval and distributed:
            dist.barrier()
        scheduler.step()

    print("==> Best Rank-1 {:.1%}, achieved at epoch {}".format(best_rank1, best_epoch))

    elapsed = round(time.time() - start_time)
    elapsed = str(datetime.timedelta(seconds=elapsed))
    train_time = str(datetime.timedelta(seconds=train_time))
    print("Finished. Total elapsed time (h:m:s): {}. Training time (h:m:s): {}.".format(elapsed, train_time))
    if distributed:
        dist.destroy_process_group()


def train(epoch, model, classifier, criterion_cla, criterion_pair, optimizer, trainloader):
    batch_cla_loss = AverageMeter()
    batch_pair_loss = AverageMeter()
    batch_part_loss = AverageMeter()
    corrects = AverageMeter()
    batch_time = AverageMeter()
    data_time = AverageMeter()

    model.train()
    classifier.train()

    end = time.time()
    for batch_idx, (imgs, pids, _, *masks) in enumerate(trainloader):
        imgs, pids = imgs.cuda(), pids.cuda()
        # Measure data loading time
        data_time.update(time.time() - end)
        # Zero the parameter gradients
        optimizer.zero_grad()
        # Forward
        features = model(imgs)
        if masks:
            features, attention = features
        outputs = classifier(features)
        _, preds = torch.max(outputs.data, 1)
        # Compute loss
        cla_loss = criterion_cla(outputs, pids)
        if dist.is_initialized():
            # Differentiable gather preserves the global triplet objective on every rank.
            global_features = torch.cat(all_gather(features), dim=0)
            global_pids = [torch.empty_like(pids) for _ in range(dist.get_world_size())]
            dist.all_gather(global_pids, pids)
            pair_loss = criterion_pair(global_features, torch.cat(global_pids))
        else:
            pair_loss = criterion_pair(features, pids)
        loss = cla_loss + pair_loss     
        if masks:
            supervision = part_loss(attention, masks[0].to(imgs.device, non_blocking=True))
            loss = loss + 0.5 * supervision
            batch_part_loss.update(supervision.item(), pids.size(0))
        # Backward + Optimize
        loss.backward()
        optimizer.step()
        # statistics
        corrects.update(torch.sum(preds == pids.data).float()/pids.size(0), pids.size(0))
        batch_cla_loss.update(cla_loss.item(), pids.size(0))
        batch_pair_loss.update(pair_loss.item(), pids.size(0))
        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

    part_summary = f'PartsLoss:{batch_part_loss.avg:.4f} ' if batch_part_loss.count else ''
    print('Epoch{0} '
          'Time:{batch_time.sum:.1f}s '
          'Data:{data_time.sum:.1f}s '
          'ClaLoss:{cla_loss.avg:.4f} '
          'PairLoss:{pair_loss.avg:.4f} '
          '{part_summary}Acc:{acc.avg:.2%} '.format(
           epoch+1, batch_time=batch_time, data_time=data_time, 
           cla_loss=batch_cla_loss, pair_loss=batch_pair_loss, acc=corrects,
           part_summary=part_summary))


def fliplr(img):
    '''flip horizontal'''
    inv_idx = torch.arange(img.size(3)-1,-1,-1).long()  # N x C x H x W
    img_flip = img.index_select(3,inv_idx)

    return img_flip


@torch.no_grad()
def extract_feature(model, dataloader):
    features, pids, camids = [], [], []
    for batch_idx, (imgs, batch_pids, batch_camids) in enumerate(dataloader):
        # Preserve upstream flip fusion with a bounded IA activation footprint.
        chunks = []
        for chunk in imgs.split(64):
            chunk = chunk.cuda(non_blocking=True)
            chunks.append((model(chunk) + model(chunk.flip(dims=(3,)))).cpu())
        batch_features = torch.cat(chunks)

        features.append(batch_features)
        pids.append(batch_pids)
        camids.append(batch_camids)
    features = torch.cat(features, 0)
    pids = torch.cat(pids, 0).numpy()
    camids = torch.cat(camids, 0).numpy()

    return features, pids, camids


def test(model, queryloader, galleryloader, distance):
    since = time.time()
    model.eval()
    # Extract features for query set
    qf, q_pids, q_camids = extract_feature(model, queryloader)
    print("Extracted features for query set, obtained {} matrix".format(qf.shape))
    # Extract features for gallery set
    gf, g_pids, g_camids = extract_feature(model, galleryloader)
    print("Extracted features for gallery set, obtained {} matrix".format(gf.shape))
    time_elapsed = time.time() - since
    print('Extracting features complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
    print("Computing CMC and mAP")
    device = next(model.parameters()).device
    blocks = distance_blocks(qf, gf.to(device), distance)
    cmc, mAP = evaluate_blocks(blocks, q_pids, g_pids, q_camids, g_camids)

    print("Results ----------------------------------------")
    print('top1:{:.1%} top5:{:.1%} top10:{:.1%} mAP:{:.1%}'.format(cmc[0], cmc[4], cmc[9], mAP))
    print("------------------------------------------------")

    return float(cmc[0])


if __name__ == '__main__':
    config = parse_option()
    main(config)
