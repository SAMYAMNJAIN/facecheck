"""FaceCheck backend: deepfake detection API + website.

Run (after step2_train.py):  uvicorn app:app --port 8000   then open http://localhost:8000
"""
import os, json, base64, tempfile
import numpy as np, cv2, torch, timm
import torchvision.transforms as T
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from config import ROOT, MODEL_DIR, DEVICE, IMG
from faceutils import FaceDetector, read_frames

BASE = str(ROOT)
MODEL_PATH = os.environ.get("MODEL_PATH", str(MODEL_DIR / "best_model.pth"))
METRICS_PATH = os.environ.get("METRICS_PATH", str(MODEL_DIR / "metrics.json"))
if not os.path.exists(MODEL_PATH):
    raise SystemExit(f"Model not found at {MODEL_PATH}. Run step1_extract_faces.py and step2_train.py first.")
VIDEO_FRAMES = 16
MAX_BYTES = 100 * 1024 * 1024
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".webm")

model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE).eval()
detector = FaceDetector(DEVICE)
to_tensor = T.Compose([T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

app = FastAPI(title="FaceCheck")


# ---------- helpers ----------
def detect_faces(frames):
    return detector.faces(frames)


@torch.no_grad()
def predict_batch(faces):
    x = torch.stack([to_tensor(Image.fromarray(f)) for f in faces]).to(DEVICE)
    return torch.sigmoid(model(x).squeeze(1)).cpu().numpy().tolist()


def gradcam(face):
    """Probability of FAKE + heatmap overlay showing where the model looked."""
    x = to_tensor(Image.fromarray(face)).unsqueeze(0).to(DEVICE)
    model.zero_grad()
    with torch.enable_grad():
        feats = model.forward_features(x)
        feats.retain_grad()
        logit = model.forward_head(feats).squeeze()
        prob = torch.sigmoid(logit).item()
        (logit if prob >= 0.5 else -logit).backward()
    w = feats.grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * feats).sum(1)).squeeze().detach().cpu().numpy()
    cam = cv2.resize(cam, (IMG, IMG))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = (0.55 * face + 0.45 * heat).astype(np.uint8)
    return prob, overlay


def data_url(rgb):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def result(kind, prob, face, overlay, face_found, frames=None):
    return {
        "kind": kind,
        "prob_fake": round(float(prob), 4),
        "label": "fake" if prob >= 0.5 else "real",
        "face_found": face_found,
        "face": data_url(face),
        "heatmap": data_url(overlay),
        "frames": frames or [],
    }


# ---------- analysis ----------
def analyze_image(data):
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, "This file couldn't be read. Upload a JPG, PNG or WEBP image, or an MP4, MOV or AVI video.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    face = detect_faces([rgb])[0]
    found = face is not None
    if not found:
        face = cv2.resize(rgb, (IMG, IMG))
    prob, overlay = gradcam(face)
    return result("image", prob, face, overlay, found)


def analyze_video(data, name):
    suffix = os.path.splitext(name)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        frames, times = read_frames(path, VIDEO_FRAMES)
    finally:
        os.remove(path)
    if not frames:
        raise HTTPException(400, "No frames could be read from this video. Try an MP4 file.")
    faces = detect_faces(frames)
    kept = [(t, f) for t, f in zip(times, faces) if f is not None]
    if not kept:
        raise HTTPException(422, "No face was found in this video. Use a clip where one face is clearly visible.")
    probs = predict_batch([f for _, f in kept])
    worst = int(np.argmax(probs))
    _, overlay = gradcam(kept[worst][1])
    timeline = [{"time": t, "prob": round(p, 4)} for (t, _), p in zip(kept, probs)]
    return result("video", float(np.mean(probs)), kept[worst][1], overlay, True, timeline)


# ---------- routes ----------
@app.post("/api/analyze")
def analyze(file: UploadFile = File(...)):
    data = file.file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "This file is larger than 100 MB. Upload a shorter clip or a single image.")
    name = (file.filename or "").lower()
    if (file.content_type or "").startswith("video/") or name.endswith(VIDEO_EXT):
        return analyze_video(data, name)
    return analyze_image(data)


@app.get("/api/info")
def info():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            return json.load(f)
    return {}


@app.get("/")
def home():
    return FileResponse(os.path.join(BASE, "static", "index.html"))
