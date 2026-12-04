import io, random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class FakeDegradation:
    def __call__(self, img):
        if random.random() < 0.7:
            w, h = img.size
            scale = random.uniform(0.2, 0.5)
            img = img.resize((int(w*scale), int(h*scale)), Image.BILINEAR)
            img = img.resize((w, h), Image.NEAREST)
        if random.random() < 0.6:
            buf = io.BytesIO()
            quality = random.randint(10, 40)
            img.save(buf, format="JPEG", quality=quality)
            buf.seek(0)
            img = Image.open(buf).copy()
        return img

class DeepfakeDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None, apply_fake_degradation=False):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.apply_fake_degradation = apply_fake_degradation
        self.fake_deg = FakeDegradation()

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')


        if self.apply_fake_degradation and self.labels[idx] == 1:
            img = self.fake_deg(img)

        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(self.labels[idx], dtype=torch.float32)