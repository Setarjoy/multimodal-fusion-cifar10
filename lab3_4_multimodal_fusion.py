"""Lab 3.4 -- Simple Multimodal Fusion: Image + Metadata

Uses real CIFAR-10 (downloaded via torchvision) with synthetic
class-correlated metadata, as in the module. To keep runtime reasonable
on a laptop CPU/MPS, we train on a subset of the full 50k/10k CIFAR-10
split (still enough to show the fusion effect clearly).
"""
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Dataset, Subset
import numpy as np

DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

DATA_ROOT = "./data"
TRAIN_SUBSET = 6000
VAL_SUBSET = 1500
EPOCHS = 8

# ---- 1. Augment CIFAR-10 with synthetic metadata ----
class CIFAR10WithMeta(Dataset):
    def __init__(self, root, train=True, transform=None):
        self.base = datasets.CIFAR10(root=root, train=train, download=True, transform=transform)
        np.random.seed(0)
        self.meta = np.array([
            self.base.targets[i] / 9.0 + np.random.randn() * 0.1
            for i in range(len(self.base))
        ], dtype=np.float32)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, label = self.base[idx]
        meta = torch.tensor([self.meta[idx]])
        return img, meta, label

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,) * 3, (0.5,) * 3)
])

print("Downloading/loading CIFAR-10 ...")
train_ds_full = CIFAR10WithMeta(DATA_ROOT, train=True, transform=transform)
val_ds_full = CIFAR10WithMeta(DATA_ROOT, train=False, transform=transform)

train_ds = Subset(train_ds_full, list(range(TRAIN_SUBSET)))
val_ds = Subset(val_ds_full, list(range(VAL_SUBSET)))
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=64)

# ---- 2. Image-only baseline ----
class ImageOnlyModel(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten()
        )
        self.head = nn.Linear(64, num_classes)

    def forward(self, img, meta=None):
        return self.head(self.cnn(img))

# ---- 3. Multimodal model (late fusion) ----
class MultimodalModel(nn.Module):
    def __init__(self, meta_dim=1, num_classes=10):
        super().__init__()
        self.img_encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten()
        )
        self.meta_encoder = nn.Sequential(
            nn.Linear(meta_dim, 16), nn.ReLU(),
            nn.Linear(16, 16)
        )
        self.fusion_head = nn.Sequential(
            nn.Linear(64 + 16, 64), nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, img, meta):
        img_feat = self.img_encoder(img)
        meta_feat = self.meta_encoder(meta)
        fused = torch.cat([img_feat, meta_feat], dim=1)
        return self.fusion_head(fused)

# ---- 4. Training and comparison ----
def run_experiment(model, name, epochs=EPOCHS):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    model.to(DEVICE)
    for epoch in range(1, epochs + 1):
        model.train()
        for img, meta, label in train_loader:
            img, meta, label = img.to(DEVICE), meta.to(DEVICE), label.to(DEVICE)
            opt.zero_grad()
            out = model(img, meta)
            loss = criterion(out, label)
            loss.backward()
            opt.step()
    model.eval()
    correct, total = 0, 0
    per_class_correct = np.zeros(10)
    per_class_total = np.zeros(10)
    with torch.no_grad():
        for img, meta, label in val_loader:
            img, meta, label = img.to(DEVICE), meta.to(DEVICE), label.to(DEVICE)
            pred = model(img, meta).argmax(1)
            correct += (pred == label).sum().item()
            total += label.size(0)
            for c in range(10):
                mask = label == c
                per_class_total[c] += mask.sum().item()
                per_class_correct[c] += (pred[mask] == c).sum().item()
    acc = correct / total
    print(f"[{name}] Val Accuracy: {acc:.3f}")
    return acc, per_class_correct / np.maximum(per_class_total, 1)

img_only_acc, img_only_per_class = run_experiment(ImageOnlyModel(), "Image-Only")
multimodal_acc, multimodal_per_class = run_experiment(MultimodalModel(), "Multimodal (Image + Meta)")

print(f"\nImprovement from metadata: {(multimodal_acc - img_only_acc) * 100:.1f}%")

classes = ['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
print(f"\n{'Class':<8}{'Image-Only':<12}{'Multimodal':<12}")
for i, c in enumerate(classes):
    print(f"{c:<8}{img_only_per_class[i]:<12.3f}{multimodal_per_class[i]:<12.3f}")
