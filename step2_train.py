"""STEP 2: train the deepfake detector, evaluate it and save everything to models/.

Run:  python step2_train.py
Creates: models/best_model.pth, models/metrics.json, models/results.png, models/gradcam.png
"""
import os, json
import cv2, numpy as np, pandas as pd, torch, torch.nn as nn, timm
import torchvision.transforms as T
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix, roc_curve
from config import FACE_DIR, MODEL_DIR, DEVICE, GPU, IMG, BATCH, EPOCHS, LR, SEED

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
train_tf = T.Compose([T.RandomResizedCrop(IMG, scale=(0.8, 1)), T.RandomHorizontalFlip(),
                      T.ColorJitter(0.15, 0.15, 0.1), T.RandomApply([T.GaussianBlur(3)], p=0.2),
                      T.ToTensor(), T.Normalize(MEAN, STD)])
val_tf = T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), T.Normalize(MEAN, STD)])


class FaceDS(Dataset):
    def __init__(self, d, tf): self.d, self.tf = d, tf
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        r = self.d.iloc[i]
        return self.tf(Image.open(r.path).convert("RGB")), torch.tensor(r.label, dtype=torch.float32)


def split_by_group(df):
    """80/20 split where frames of one clip never end up in both sets. Retries until both classes are in val."""
    for seed in range(SEED, SEED + 50):
        tr, va = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(df, df.label, df.group))
        if df.iloc[va].label.nunique() == 2 and df.iloc[tr].label.nunique() == 2:
            return df.iloc[tr].reset_index(drop=True), df.iloc[va].reset_index(drop=True)
    raise SystemExit("Could not make a split with both real and fake in validation. Add more files to data/.")


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    csv = FACE_DIR / "faces.csv"
    if not csv.exists():
        raise SystemExit("faces/faces.csv not found. Run: python step1_extract_faces.py")
    df = pd.read_csv(csv)
    MODEL_DIR.mkdir(exist_ok=True)
    train_df, val_df = split_by_group(df)
    print(f"Device: {DEVICE}")
    print(f"Train: {len(train_df)} faces from {train_df.video.nunique()} clips | "
          f"Validation: {len(val_df)} faces from {val_df.video.nunique()} clips")

    workers = 2 if (GPU and os.name != "nt") else 0
    train_dl = DataLoader(FaceDS(train_df, train_tf), BATCH, shuffle=True, num_workers=workers, drop_last=len(train_df) > BATCH)
    val_dl = DataLoader(FaceDS(val_df, val_tf), BATCH, num_workers=workers)

    model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=1).to(DEVICE)
    n_real, n_fake = (train_df.label == 0).sum(), (train_df.label == 1).sum()
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_real / max(n_fake, 1)], device=DEVICE))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * len(train_dl), pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=GPU)

    @torch.no_grad()
    def predict_all(dl):
        model.eval(); out = []
        for x, _ in dl:
            with torch.autocast("cuda", enabled=GPU):
                out.append(torch.sigmoid(model(x.to(DEVICE)).squeeze(1)).float().cpu())
        return torch.cat(out).numpy()

    # ---------------- train ----------------
    best_path, best = MODEL_DIR / "best_model.pth", -1
    for ep in range(EPOCHS):
        model.train(); total = 0
        for x, y in tqdm(train_dl, desc=f"epoch {ep + 1}/{EPOCHS}"):
            opt.zero_grad()
            with torch.autocast("cuda", enabled=GPU):
                loss = crit(model(x.to(DEVICE)).squeeze(1), y.to(DEVICE))
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            total += loss.item() * len(x)
        p = predict_all(val_dl)
        auc = roc_auc_score(val_df.label, p)
        print(f"  epoch {ep + 1}: loss={total / len(train_dl.dataset):.4f}  val AUC={auc:.4f}  "
              f"val acc={accuracy_score(val_df.label, p > 0.5):.4f}")
        if auc > best:
            best = auc; torch.save(model.state_dict(), best_path)

    # ---------------- evaluate ----------------
    model.load_state_dict(torch.load(best_path, map_location=DEVICE)); model.eval()
    val_df["prob"] = predict_all(val_dl)
    y, p = val_df.label.values, val_df.prob.values
    vid = val_df.groupby("video").agg(label=("label", "first"), prob=("prob", "mean"))
    per_method = {}
    for m in ["Real"] + sorted(x for x in val_df.method.unique() if x != "Real"):
        s = val_df[val_df.method == m]
        if len(s):
            per_method["Real (original)" if m == "Real" else m] = round(float(((s.prob > 0.5) == (s.label == 1)).mean()), 4)
    metrics = {
        "frame_auc": round(float(roc_auc_score(y, p)), 4),
        "video_auc": round(float(roc_auc_score(vid.label, vid.prob)), 4) if vid.label.nunique() == 2 else None,
        "accuracy": round(float(accuracy_score(y, p > 0.5)), 4),
        "f1": round(float(f1_score(y, p > 0.5)), 4),
        "per_method": per_method,
        "n_train_videos": int(train_df.video.nunique()), "n_val_videos": int(val_df.video.nunique()),
        "backbone": "EfficientNet-B0", "epochs": EPOCHS,
    }
    if metrics["video_auc"] is None:
        metrics["video_auc"] = metrics["frame_auc"]
    json.dump(metrics, open(MODEL_DIR / "metrics.json", "w"), indent=2)
    print("\nRESULTS\n" + json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    fpr, tpr, _ = roc_curve(y, p)
    ax[0].plot(fpr, tpr, lw=2, label=f"AUC = {metrics['frame_auc']:.3f}"); ax[0].plot([0, 1], [0, 1], "--", c="grey")
    ax[0].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate"); ax[0].legend()
    cm = confusion_matrix(y, p > 0.5)
    ax[1].imshow(cm, cmap="Blues")
    ax[1].set(title="Confusion matrix", xticks=[0, 1], yticks=[0, 1], xticklabels=["Real", "Fake"],
              yticklabels=["Real", "Fake"], xlabel="Predicted", ylabel="True")
    for i in range(2):
        for j in range(2):
            ax[1].text(j, i, cm[i, j], ha="center", va="center", fontsize=15, color="white" if cm[i, j] > cm.max() / 2 else "black")
    names, vals = list(per_method), [v * 100 for v in per_method.values()]
    ax[2].barh(names, vals, color=["#12805C"] + ["#2B4CC9"] * (len(names) - 1)); ax[2].invert_yaxis()
    ax[2].set(title="Accuracy by category", xlim=(0, 105), xlabel="%")
    for i, v in enumerate(vals):
        ax[2].text(v + 1, i, f"{v:.0f}%", va="center")
    plt.tight_layout(); plt.savefig(MODEL_DIR / "results.png", dpi=150); plt.close()

    # ---------------- Grad-CAM examples ----------------
    def gradcam(face):
        x = val_tf(Image.fromarray(face)).unsqueeze(0).to(DEVICE)
        model.zero_grad()
        feats = model.forward_features(x); feats.retain_grad()
        logit = model.forward_head(feats).squeeze(); prob = torch.sigmoid(logit).item()
        (logit if prob >= 0.5 else -logit).backward()
        cam = torch.relu((feats.grad.mean((2, 3), keepdim=True) * feats).sum(1)).squeeze().detach().cpu().numpy()
        cam = cv2.resize(cam, (IMG, IMG)); cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        return prob, (0.55 * face + 0.45 * heat).astype(np.uint8)

    k = min(4, (val_df.label == 0).sum(), (val_df.label == 1).sum())
    samples = pd.concat([val_df[val_df.label == 0].sample(k, random_state=1), val_df[val_df.label == 1].sample(k, random_state=1)])
    fig, ax = plt.subplots(2, 2 * k, figsize=(2.5 * 2 * k, 5.6), squeeze=False)
    for c, (_, r) in enumerate(samples.iterrows()):
        face = np.array(Image.open(r.path).convert("RGB")); prob, ov = gradcam(face)
        ax[0, c].imshow(face); ax[0, c].set_title(f"{r.method}\nP(fake)={prob:.2f}", fontsize=9)
        ax[1, c].imshow(ov)
        for a in ax[:, c]:
            a.axis("off")
    plt.suptitle("Top: face   Bottom: Grad-CAM (where the model looked)"); plt.tight_layout()
    plt.savefig(MODEL_DIR / "gradcam.png", dpi=150); plt.close()

    print(f"\nSaved model, metrics.json, results.png and gradcam.png in {MODEL_DIR}")
    print("Next: uvicorn app:app --port 8000   then open http://localhost:8000")


if __name__ == "__main__":
    main()
