"""Settings shared by all scripts. Edit the numbers here if you want."""
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"        # data/real/... and data/fake/... (or FaceForensics++ folders)
FACE_DIR = ROOT / "faces"       # face crops are written here by step1
MODEL_DIR = ROOT / "models"     # best_model.pth, metrics.json and charts are written here by step2

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU = DEVICE == "cuda"

# Folder names treated as REAL. Every other folder inside data/ is treated as FAKE.
REAL_NAMES = {"real", "original", "authentic", "celeb-real", "youtube-real", "original_sequences"}

# Smaller defaults on CPU so training finishes in reasonable time.
MAX_VIDEOS_PER_CLASS = 300 if GPU else 300
MAX_IMAGES_PER_CLASS = 4000 if GPU else 800
FRAMES_PER_VIDEO = 8 if GPU else 5
IMG = 224
BATCH = 64 if GPU else 32
EPOCHS = 8 if GPU else 4
LR = 3e-4
SEED = 42

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def is_real(folder_name):
    return folder_name.lower() in REAL_NAMES
