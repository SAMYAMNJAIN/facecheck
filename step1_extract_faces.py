"""STEP 1: find faces in your videos and photos and save them as 224x224 crops.

Put your files in:
    data/real/   real videos and photos
    data/fake/   deepfake videos and photos
(FaceForensics++ folders also work: data/original, data/Deepfakes, data/Face2Face, ...)

Run:  python step1_extract_faces.py
"""
import random
import pandas as pd
from tqdm import tqdm
from config import (DATA_DIR, FACE_DIR, DEVICE, SEED, MAX_VIDEOS_PER_CLASS, MAX_IMAGES_PER_CLASS,
                    FRAMES_PER_VIDEO, VIDEO_EXT, IMAGE_EXT, is_real)
from faceutils import FaceDetector, read_frames, imread_rgb, imwrite_rgb


def main():
    random.seed(SEED)
    folders = [d for d in sorted(DATA_DIR.iterdir()) if d.is_dir()] if DATA_DIR.exists() else []
    real_dirs = [d for d in folders if is_real(d.name)]
    fake_dirs = [d for d in folders if not is_real(d.name)]

    print(f"Device: {DEVICE}\nData folder: {DATA_DIR}\n")
    for d in folders:
        n_v = sum(1 for p in d.rglob("*") if p.suffix.lower() in VIDEO_EXT)
        n_i = sum(1 for p in d.rglob("*") if p.suffix.lower() in IMAGE_EXT)
        print(f"  {d.name:22s} -> {'REAL' if is_real(d.name) else 'FAKE'}   {n_v} videos, {n_i} photos")
    if not real_dirs or not fake_dirs:
        print("\nERROR: data/ needs at least one REAL folder (e.g. data/real) and one FAKE folder (e.g. data/fake).")
        return

    detector = FaceDetector(DEVICE)
    FACE_DIR.mkdir(exist_ok=True)
    rows = []
    for d in folders:
        label = 0 if is_real(d.name) else 1
        n_dirs = len(real_dirs) if label == 0 else len(fake_dirs)        # keep real and fake balanced
        vcap = max(10, MAX_VIDEOS_PER_CLASS // n_dirs)
        icap = max(50, MAX_IMAGES_PER_CLASS // n_dirs)
        files = [p for p in d.rglob("*") if p.is_file()]
        videos = [p for p in files if p.suffix.lower() in VIDEO_EXT]
        images = [p for p in files if p.suffix.lower() in IMAGE_EXT]
        random.shuffle(videos); random.shuffle(images)
        method = "Real" if label == 0 else d.name
        out = FACE_DIR / d.name
        out.mkdir(exist_ok=True)

        for p in tqdm(videos[:vcap], desc=f"{d.name} videos"):
            frames, _ = read_frames(p, FRAMES_PER_VIDEO)
            if not frames:
                continue
            group = p.stem.split("_")[0]          # FF++: fake 000_003 is grouped with real 000
            for i, face in enumerate(detector.faces(frames)):
                if face is None:
                    continue
                fp = out / f"v_{p.stem}_{i}.jpg"
                imwrite_rgb(fp, face)
                rows.append((str(fp), label, method, group, f"{d.name}/{p.stem}"))

        for p in tqdm(images[:icap], desc=f"{d.name} photos"):
            rgb = imread_rgb(p)
            if rgb is None:
                continue
            face = detector.faces([rgb])[0]
            if face is None:
                continue
            group = p.parent.name if p.parent != d else p.stem   # frames stored per-video stay together
            fp = out / f"i_{p.parent.name}_{p.stem}.jpg"
            imwrite_rgb(fp, face)
            rows.append((str(fp), label, method, group, f"{d.name}/{group}"))

    df = pd.DataFrame(rows, columns=["path", "label", "method", "group", "video"])
    df.to_csv(FACE_DIR / "faces.csv", index=False)
    print("\nFaces saved:")
    print(df.groupby(["method", "label"]).size().to_string())
    print(f"\nDone. {len(df)} faces in {FACE_DIR}. Next: python step2_train.py")


if __name__ == "__main__":
    main()
