# split_data.py
import os
import shutil
import random
from pathlib import Path


def find_data_paths():
    """Automatically find the correct data paths on Windows"""
    possible_paths = [
        Path("data/raw/real_and_fake_face"),
        Path("data/real_and_fake_face"),
        Path("data/real_and_fake_face_detection/real_and_fake_face"),
        Path("data/raw"),
        Path("data")
    ]

    for path in possible_paths:
        real_path = path / "training_real"
        fake_path = path / "training_fake"
        if real_path.exists() and fake_path.exists():
            print(f"✅ Found data at: {path}")
            return real_path, fake_path

    # If not found, search recursively
    print("🔍 Searching for dataset recursively...")
    for root, dirs, files in os.walk("data"):
        if "training_real" in dirs and "training_fake" in dirs:
            real_path = Path(root) / "training_real"
            fake_path = Path(root) / "training_fake"
            print(f"✅ Found data at: {root}")
            return real_path, fake_path

    print("❌ Could not find training_real and training_fake folders")
    return None, None


# Constants
DST = Path("data/processed")
train_frac = 0.8
val_frac = 0.1
test_frac = 0.1


def make_dirs():
    """Create directory structure"""
    for split in ["train", "val", "test"]:
        (DST / split / "real").mkdir(parents=True, exist_ok=True)
        (DST / split / "fake").mkdir(parents=True, exist_ok=True)


def distribute(real_src, fake_src):
    """Split files into train/val/test"""
    # Real images
    if real_src.exists():
        real_files = [p for p in real_src.iterdir() if p.suffix.lower() in [".jpg", ".jpeg", ".png"]]
        random.shuffle(real_files)

        n_real = len(real_files)
        n_train = int(n_real * train_frac)
        n_val = int(n_real * val_frac)

        print(f"📊 Real images: {n_real} -> train: {n_train}, val: {n_val}, test: {n_real - n_train - n_val}")

        for i, f in enumerate(real_files):
            if i < n_train:
                dst = DST / "train" / "real" / f.name
            elif i < n_train + n_val:
                dst = DST / "val" / "real" / f.name
            else:
                dst = DST / "test" / "real" / f.name
            shutil.copy(f, dst)
    else:
        print(f"❌ Real images not found at: {real_src}")

    # Fake images
    if fake_src.exists():
        fake_files = [p for p in fake_src.iterdir() if p.suffix.lower() in [".jpg", ".jpeg", ".png"]]
        random.shuffle(fake_files)

        n_fake = len(fake_files)
        n_train = int(n_fake * train_frac)
        n_val = int(n_fake * val_frac)

        print(f"📊 Fake images: {n_fake} -> train: {n_train}, val: {n_val}, test: {n_fake - n_train - n_val}")

        for i, f in enumerate(fake_files):
            if i < n_train:
                dst = DST / "train" / "fake" / f.name
            elif i < n_train + n_val:
                dst = DST / "val" / "fake" / f.name
            else:
                dst = DST / "test" / "fake" / f.name
            shutil.copy(f, dst)
    else:
        print(f"❌ Fake images not found at: {fake_src}")


if __name__ == "__main__":
    print("📁 ORGANIZING DATASET")
    print("=" * 50)

    # Find the correct source paths
    real_src, fake_src = find_data_paths()

    if real_src and fake_src:
        make_dirs()
        distribute(real_src, fake_src)
        print("\n✅ Done splitting files into data/processed")

        # Verify the result
        print("\n📁 Final structure:")
        train_real = len(list((DST / "train" / "real").iterdir()))
        train_fake = len(list((DST / "train" / "fake").iterdir()))
        val_real = len(list((DST / "val" / "real").iterdir()))
        val_fake = len(list((DST / "val" / "fake").iterdir()))
        test_real = len(list((DST / "test" / "real").iterdir()))
        test_fake = len(list((DST / "test" / "fake").iterdir()))

        print(f"Train - Real: {train_real}, Fake: {train_fake}")
        print(f"Val   - Real: {val_real}, Fake: {val_fake}")
        print(f"Test  - Real: {test_real}, Fake: {test_fake}")
        print(f"Total - Real: {train_real + val_real + test_real}, Fake: {train_fake + val_fake + test_fake}")
    else:
        print("❌ Could not find the dataset. Please check your download.")