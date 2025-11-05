# train.py (Optimized version)
import os
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.optim import Adam
import time
import json

# Suppress warnings
import warnings

warnings.filterwarnings("ignore")

# Import your VGGGramNet model
try:
    from enhanced_gan_detector import VGGGramNet

    print("✅ Using VGGGramNet from enhanced_gan_detector.py")
except ImportError:
    # SIMPLER fallback CNN for faster training
    class VGGGramNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            )
            self.classifier = nn.Sequential(
                nn.AdaptiveAvgPool2d((7, 7)),
                nn.Flatten(),
                nn.Linear(64 * 7 * 7, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(128, 1),
                nn.Sigmoid()
            )

        def forward(self, x):
            x = self.features(x)
            x = self.classifier(x)
            return x


    print("⚠️ Using simpler CNN for faster training")


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for i, (imgs, labels) in enumerate(loader):
        imgs = imgs.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        preds = (outputs >= 0.5).long().squeeze(1)
        correct += (preds == labels.long().squeeze(1)).sum().item()
        total += imgs.size(0)

        # Print progress every 10 batches
        if i % 10 == 0:
            print(f'  Batch {i}/{len(loader)} - Loss: {loss.item():.4f}')

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = correct / total if total > 0 else 0
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.float().unsqueeze(1).to(device)
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * imgs.size(0)
        preds = (outputs >= 0.5).long().squeeze(1)
        correct += (preds == labels.long().squeeze(1)).sum().item()
        total += imgs.size(0)

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = correct / total if total > 0 else 0
    return epoch_loss, epoch_acc


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Faster transforms with smaller image size
    transform = transforms.Compose([
        transforms.Resize((128, 128)),  # Smaller for faster training
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Load datasets
    data_dir = Path(args.data_dir) / "processed"
    train_ds = ImageFolder(data_dir / "train", transform=transform)
    val_ds = ImageFolder(data_dir / "val", transform=transform)

    print(f"📊 Dataset Info:")
    print(f"Training samples: {len(train_ds)}")
    print(f"Validation samples: {len(val_ds)}")
    print(f"Classes: {train_ds.classes}")

    # Smaller batch size for CPU
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0,
                              pin_memory=False)  # pin_memory=False for CPU
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=False)

    # Model
    model = VGGGramNet()
    model = model.to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.BCELoss()
    optimizer = Adam(model.parameters(), lr=args.lr)

    best_val_loss = float('inf')
    os.makedirs(args.save_dir, exist_ok=True)

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": []
    }

    print(f"\n🚀 Starting training for {args.epochs} epochs...")
    print(f"💡 Learning rate: {args.lr}, Batch size: {args.batch_size}")

    for epoch in range(1, args.epochs + 1):
        print(f"\n📍 Epoch {epoch}/{args.epochs}")
        t0 = time.time()

        # Training
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)

        # Validation
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        # Store history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Print progress
        epoch_time = time.time() - t0
        print(f'✅ Epoch {epoch:2d} completed in {epoch_time:.1f}s')
        print(f'   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}')
        print(f'   Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}')

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
            torch.save(ckpt, os.path.join(args.save_dir, "best_model.pth"))
            print(f"💾 Saved best model (val_acc: {val_acc:.4f})")

    print(f"\n🎯 Training completed!")
    print(f"📁 Best model saved to: {args.save_dir}/best_model.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--epochs", type=int, default=5)  # Reduced epochs
    parser.add_argument("--batch_size", type=int, default=4)  # Smaller batch size
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--save_dir", type=str, default="trained_models")
    args = parser.parse_args()

    main(args)