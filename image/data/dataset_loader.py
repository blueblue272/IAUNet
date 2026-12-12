import os.path as osp
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms import Compose
from torchvision.transforms.functional import hflip, pil_to_tensor


def read_image(img_path):
    """Keep reading image until succeed.
    This can avoid IOError incurred by heavy IO process."""
    got_img = False
    if not osp.exists(img_path):
        raise IOError("{} does not exist".format(img_path))
    while not got_img:
        try:
            img = Image.open(img_path).convert('RGB')
            got_img = True
        except IOError:
            print("IOError incurred when reading '{}'. Will redo. Don't worry. Just chill.".format(img_path))
            pass
    return img


class ImageDataset(Dataset):
    """Image Person ReID Dataset"""
    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        img_path, pid, camid = self.dataset[index]
        img = read_image(img_path)
        if self.transform is not None:
            img = self.transform(img)
        return img, pid, camid


class PartImageDataset(ImageDataset):
    """Read indexed masks with the same geometric augmentation as the image."""
    def __init__(self, dataset, transform, image_root, mask_root):
        super().__init__(dataset, transform)
        self.crop, flip, *remaining = transform.transforms
        self.flip_probability = flip.p
        self.image_only = Compose(remaining)
        image_root = Path(image_root)
        self.masks = []
        for image, _, _ in dataset:
            path = Path(mask_root) / Path(image).relative_to(image_root).with_suffix(".png")
            if not path.is_file():
                raise FileNotFoundError(path)
            self.masks.append(path)

    def __getitem__(self, index):
        path, pid, camera = self.dataset[index]
        image = read_image(path)
        with Image.open(self.masks[index]) as source:
            if source.mode not in ("L", "P") or source.size != image.size:
                raise ValueError(f"Invalid or misaligned part mask: {self.masks[index]}")
            image, mask = self.crop(image, source)
        if torch.rand(1) < self.flip_probability:
            image, mask = hflip(image), hflip(mask)
        labels = pil_to_tensor(mask).squeeze(0)
        if labels.dtype != torch.uint8 or labels.max() > 4:
            raise ValueError(f"Invalid indexed part labels: {self.masks[index]}")
        return self.image_only(image), pid, camera, labels
