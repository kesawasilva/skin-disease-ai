"""Training logic for the skin disease model."""
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

DATA_DIR = Path("data/train")
MODEL_DIR = Path("model")
MODEL_PATH = MODEL_DIR / "skin_model.pth"
CLASSES_PATH = MODEL_DIR / "classes.json"

IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_transforms():
    """Return (training transforms, validation/prediction transforms)."""
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, val_tf


def build_model(num_classes, pretrained=True):
    """EfficientNet-B0 with a new final layer for our diseases."""
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def _set_backbone_trainable(model, trainable):
    for p in model.features.parameters():
        p.requires_grad = trainable


def _make_split(dataset, max_per_class, val_fraction=0.15, seed=42):
    """Cap images per class (to balance) and split into train / validation."""
    rng = random.Random(seed)
    by_class = {}
    for idx, label in enumerate(dataset.targets):
        by_class.setdefault(label, []).append(idx)

    train_idx, val_idx = [], []
    for label, idxs in by_class.items():
        rng.shuffle(idxs)
        idxs = idxs[:max_per_class]
        n_val = max(1, int(len(idxs) * val_fraction))
        val_idx += idxs[:n_val]
        train_idx += idxs[n_val:]
    return train_idx, val_idx


def train_model(epochs=6, max_per_class=1500, batch_size=32, progress_callback=print):
    """Train on everything inside data/train and save the model."""
    log = progress_callback or (lambda msg: None)
    MODEL_DIR.mkdir(exist_ok=True)

    if not DATA_DIR.exists() or not any(DATA_DIR.iterdir()):
        raise FileNotFoundError("No data found in data/train. Add disease folders first.")

    train_tf, val_tf = get_transforms()
    train_full = datasets.ImageFolder(DATA_DIR, transform=train_tf)
    val_full = datasets.ImageFolder(DATA_DIR, transform=val_tf)
    classes = train_full.classes
    log(f"Found {len(classes)} diseases: {classes}")
    log(f"Total images found: {len(train_full)}")

    train_idx, val_idx = _make_split(train_full, max_per_class)
    train_loader = DataLoader(Subset(train_full, train_idx), batch_size=batch_size,
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(Subset(val_full, val_idx), batch_size=batch_size,
                            shuffle=False, num_workers=0)
    log(f"Training on {len(train_idx)} images, validating on {len(val_idx)} images")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Using device: {device}")
    model = build_model(len(classes), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()

    freeze_epochs = max(1, epochs // 3)
    best_acc = 0.0
    optimizer = None

    for epoch in range(epochs):
        # Phase 1: train only the new final layer. Phase 2: fine-tune everything.
        if epoch == 0:
            _set_backbone_trainable(model, False)
            optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)
        elif epoch == freeze_epochs:
            _set_backbone_trainable(model, True)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        model.train()
        running_loss = 0.0
        for step, (images, labels) in enumerate(train_loader, start=1):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            if step % 20 == 0:
                log(f"  epoch {epoch + 1}/{epochs}, batch {step}/{len(train_loader)}")

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                preds = model(images).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        acc = correct / total
        log(f"Epoch {epoch + 1}/{epochs} done | loss {running_loss / len(train_loader):.3f} "
            f"| validation accuracy {acc * 100:.1f}%")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), MODEL_PATH)
            CLASSES_PATH.write_text(json.dumps(classes, indent=2))
            log("  -> saved new best model")

    log(f"Training finished. Best validation accuracy: {best_acc * 100:.1f}%")
    return best_acc