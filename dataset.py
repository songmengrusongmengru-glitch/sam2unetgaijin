import os
import inspect
import cv2
import numpy as np
import torch
import albumentations as A
from PIL import Image
from torch.utils.data import Dataset
from albumentations.pytorch import ToTensorV2


def _build_geom_kwargs(transform_cls, image_interp=cv2.INTER_LINEAR, mask_interp=cv2.INTER_NEAREST):
    kwargs = {"interpolation": image_interp}
    # Albumentations>=2 supports explicit mask_interpolation; older versions use nearest for masks by default.
    if "mask_interpolation" in inspect.signature(transform_cls).parameters:
        kwargs["mask_interpolation"] = mask_interp
    return kwargs


def _binarize_mask(mask, **kwargs):
    mask = mask.astype(np.float32)
    if mask.max() > 1.0:
        mask = mask / 255.0
    return (mask > 0.5).astype(np.float32)


class FullDataset(Dataset):
    def __init__(self, image_root, gt_root, size, mode):
        self.images = [os.path.join(image_root, f) for f in os.listdir(image_root) if f.endswith('.jpg') or f.endswith('.png')]
        self.gts = [os.path.join(gt_root, f) for f in os.listdir(gt_root) if f.endswith('.png')]
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)
        self.mode = mode
        fixed_size = size

        if mode == 'train':
            rrc_kwargs = _build_geom_kwargs(A.RandomResizedCrop)
            rot_kwargs = _build_geom_kwargs(A.Rotate)
            self.transform = A.Compose([
                A.RandomResizedCrop(size=(fixed_size, fixed_size), scale=(0.8, 1.0), ratio=(0.9, 1.1), p=0.5, **rrc_kwargs),
                A.HorizontalFlip(p=0.5),
                A.Rotate(limit=20, border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0, p=0.5, **rot_kwargs),
                A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05, p=0.5),
                A.GaussianBlur(blur_limit=(3, 5), p=0.3),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], max_pixel_value=255.0),
                A.Lambda(mask=_binarize_mask),
                ToTensorV2(),
            ])
        else:
            resize_kwargs = _build_geom_kwargs(A.Resize)
            self.transform = A.Compose([
                A.Resize(height=fixed_size, width=fixed_size, **resize_kwargs),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], max_pixel_value=255.0),
                A.Lambda(mask=_binarize_mask),
                ToTensorV2(),
            ])

    def __getitem__(self, idx):
        image = self.rgb_loader(self.images[idx])
        label = self.binary_loader(self.gts[idx])
        image = np.array(image)
        label = np.array(label)

        data = self.transform(image=image, mask=label)
        image = data["image"]
        label = data["mask"]

        if label.ndim == 2:
            label = label.unsqueeze(0)
        elif label.ndim == 3 and label.shape[0] != 1:
            label = label[:1, ...]
        label = label.to(torch.float32)

        return {"image": image, "label": label}

    def __len__(self):
        return len(self.images)

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('L')
        

class TestDataset:
    def __init__(self, image_root, gt_root, size):
        self.images = [os.path.join(image_root, f) for f in os.listdir(image_root) if f.endswith('.jpg') or f.endswith('.png')]
        self.gts = [os.path.join(gt_root, f) for f in os.listdir(gt_root) if f.endswith('.png')]
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)
        fixed_size = size
        resize_kwargs = _build_geom_kwargs(A.Resize)
        self.transform = A.Compose([
            A.Resize(height=fixed_size, width=fixed_size, **resize_kwargs),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], max_pixel_value=255.0),
            A.Lambda(mask=_binarize_mask),
            ToTensorV2(),
        ])
        self.size = len(self.images)
        self.index = 0

    def load_data(self):
        image = self.rgb_loader(self.images[self.index])
        gt = self.binary_loader(self.gts[self.index])
        data = self.transform(image=np.array(image), mask=np.array(gt))
        image = data["image"].unsqueeze(0)
        gt = data["mask"].cpu().numpy().astype(np.float32)

        name = self.images[self.index].split('/')[-1]

        self.index += 1
        return image, gt, name

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('L')
