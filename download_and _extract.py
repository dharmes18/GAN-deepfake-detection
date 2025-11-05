# download_and_extract.py
import os
import zipfile
from pathlib import Path
import shutil


def download_dataset():
    """Download dataset using kaggle API"""
    print("📥 Downloading dataset...")
    try:
        os.system("kaggle datasets download -d ciplab/real-and-fake-face-detection -p data")
        print("✅ Download completed!")
        return True
    except Exception as e:
        print(f"❌ Download failed: {e}")
        return False


def extract_dataset():
    """Extract zip file using Python"""
    zip_path = "data/real-and-fake-face-detection.zip"

    if not os.path.exists(zip_path):
        print("❌ Zip file not found!")
        return False

    print("📦 Extracting dataset...")
    try:
        # Create extraction directory
        extract_dir = Path("data/raw")
        extract_dir.mkdir(parents=True, exist_ok=True)

        # Extract zip file
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)

        print("✅ Extraction completed!")

        # Show what was extracted
        print("📁 Extracted contents:")
        for item in extract_dir.iterdir():
            if item.is_dir():
                print(f"   📂 {item.name}")
                for subitem in item.iterdir():
                    print(f"     📄 {subitem.name}")
            else:
                print(f"   📄 {item.name}")

        return True

    except Exception as e:
        print(f"❌ Extraction failed: {e}")
        return False


def cleanup_duplicates():
    """Clean up any duplicate folders"""
    data_dir = Path("data")

    # Remove any existing processed data
    if (data_dir / "processed").exists():
        shutil.rmtree(data_dir / "processed")
        print("🧹 Cleaned existing processed data")

    # Ensure clean structure
    if (data_dir / "raw" / "real_and_fake_face").exists():
        print("✅ Data is in correct location: data/raw/real_and_fake_face/")
        return True
    else:
        print("❌ Data not found in expected location")
        return False


if __name__ == "__main__":
    print("🎭 REAL vs FAKE FACE DATASET SETUP")
    print("=" * 50)

    # Clean up first
    if Path("data").exists():
        shutil.rmtree("data")
        print("🧹 Cleaned existing data folder")

    # Download and extract
    if download_dataset() and extract_dataset():
        cleanup_duplicates()
        print("\n✅ Dataset setup completed!")
        print("📁 Final structure: data/raw/real_and_fake_face/")
        print("➡️ Next: Run 'python split_data.py'")
    else:
        print("❌ Setup failed!")