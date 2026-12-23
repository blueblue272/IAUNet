# IAUnet

PyTorch implementation of **IAUnet: Global Context-Aware Feature Learning for Person Reidentification**.

## Model weights

| Dataset | Checkpoint |
|---|---|
| Market-1501 | [iaunet_market1501.pth.tar](https://github.com/SimleHeart/IAUNet/releases/download/v1.0.0/iaunet_market1501.pth.tar) |
| MSMT17 | [iaunet_msmt17.pth.tar](https://github.com/SimleHeart/IAUNet/releases/download/v1.0.0/iaunet_msmt17.pth.tar) |
| MARS | [iaunet_mars.pth.tar](https://github.com/SimleHeart/IAUNet/releases/download/v1.0.0/iaunet_mars.pth.tar) |

Place these weight files under `weights/`. The weights are distributed separately
from the source archive. Verify them with `sha256sum -c weights/SHA256SUMS`.
The checkpoints contain model state and checkpoint metadata. Train from
ImageNet initialization for a new experiment.


## Setup

Use Python 3.10 and install PyTorch 2.5.1 and torchvision 0.20.1 with the build
appropriate for your GPU. Install the shared dependencies with
`pip install -r requirements.txt`. Run the following commands from the repository root.

Prepare Market-1501 and MSMT17 using their standard train, query and gallery
splits. For MARS, supply the `bbox_train` and `bbox_test` image directories and
the official MARS `info/` metadata directory. Dataset images, metadata and
JPPNet weights are obtained separately.
[MARS metadata](https://github.com/liangzheng06/MARS-evaluation/tree/master/info)

## Evaluation

```bash
python image/main.py --cfg image/configs/iaunet_market1501.yaml --dataset market1501 \
  --root datasets/Market-1501-v15.09.15 --eval --gpu 0 --output runs \
  --resume weights/iaunet_market1501.pth.tar

python image/main.py --cfg image/configs/iaunet_market1501.yaml --dataset msmt17 \
  --root datasets/MSMT17 --eval --gpu 0 --output runs \
  --resume weights/iaunet_msmt17.pth.tar

python video/main.py --root datasets/MARS-v160809 --info datasets/MARS-v160809/info \
  --gpu_devices 0,1 --evaluate --all_frames --save_dir runs/mars_eval \
  --resume weights/iaunet_mars.pth.tar
```

## Training

Generate the indexed PNG masks with the JPPNet-s2 checkpoint in a separate
TensorFlow environment. Use `--split bounding_box_train` for Market-1501 and
flat-layout MSMT17. Use `--split bbox_train` for MARS. For manifest-layout
MSMT17, use `--split train` and point both commands at the directory that contains
`train/` and `list_train.txt`. The mask output mirrors the dataset's relative
frame paths.

```bash
python mask_tools/generate_part_masks.py --root datasets/MARS-v160809 \
  --split bbox_train --output masks/mars --checkpoint /path/to/model.ckpt-205632

python image/main.py --cfg image/configs/iaunet_market1501.yaml --dataset market1501 \
  --root datasets/Market-1501-v15.09.15 --part-mask-root masks/market1501 \
  --gpu 0 --output runs

python image/main.py --cfg image/configs/iaunet_market1501.yaml --dataset msmt17 \
  --root datasets/MSMT17 --part-mask-root masks/msmt17 --gpu 0 --output runs

python video/main.py --root datasets/MARS-v160809 --info datasets/MARS-v160809/info \
  --masks masks/mars/bbox_train --gpu_devices 0,1 --train_batch 32 \
  --eval_step 10 --sampled_frames --save_dir runs/mars
```

The MARS training run saves final all-frames tracklet features in
`all_frames_features.npz`. Part masks are required for training. Evaluation uses only RGB.

## Citation

```bibtex
@article{hou2020iaunet,
  author = {Hou, Ruibing and Ma, Bingpeng and Chang, Hong and Gu, Xinqian and Shan, Shiguang and Chen, Xilin},
  title = {IAUnet: Global Context-Aware Feature Learning for Person Reidentification},
  journal = {IEEE Transactions on Neural Networks and Learning Systems},
  pages = {4460--4474},
  year = {2020},
}
```

## Checkpoint policy

The trainer keeps numbered checkpoints and updates `last.pth.tar` at each
scheduled save, including the final epoch. Evaluation with `--eval` (image) or `--evaluate` (video)
loads `last.pth.tar` from the run directory unless you specify `--resume`.
Test metrics are for reporting only. They do not determine which weights are saved.
