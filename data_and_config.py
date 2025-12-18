import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


def seed_everything(seed: int = 42):
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


class BiomassDataset(Dataset):
    """
    Dataset with left-right tiling to preserve 2:1 aspect ratio.
    Returns tensor of shape [2, C, H, W].
    """
    def __init__(self, df, img_size=512, augment=None):
        self.df = df
        self.augment = augment
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img = Image.open(self.df.iloc[idx]['abs_path']).convert('RGB')

        if self.augment == 'hflip':
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        elif self.augment == 'vflip':
            img = img.transpose(Image.FLIP_TOP_BOTTOM)

        w, h = img.size
        mid = w // 2
        left = img.crop((0, 0, mid, h))
        right = img.crop((mid, 0, w, h))

        return torch.stack([
            self.transform(left),
            self.transform(right)
        ])
