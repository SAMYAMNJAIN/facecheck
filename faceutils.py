"""Face detection and file helpers used by training and by the website."""
import cv2
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN

IMG = 224


def imread_rgb(path):
    """Read an image (works with non-English characters in Windows paths)."""
    bgr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def imwrite_rgb(path, rgb):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    if ok:
        buf.tofile(str(path))


def read_frames(path, n):
    """n evenly spaced RGB frames from a video, plus their timestamps in seconds."""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frames, times = [], []
    for idx in np.linspace(0, max(total - 1, 0), n, dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, f = cap.read()
        if ok:
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            times.append(round(idx / fps, 2))
    cap.release()
    return frames, times


def square_crop(rgb, box, scale=1.3):
    x1, y1, x2, y2 = box
    cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * scale / 2
    h, w = rgb.shape[:2]
    f = rgb[int(max(cy - s, 0)):int(min(cy + s, h)), int(max(cx - s, 0)):int(min(cx + s, w))]
    return None if f.size == 0 else cv2.resize(f, (IMG, IMG))


class FaceDetector:
    def __init__(self, device="cpu", detect_size=720):
        self.mtcnn = MTCNN(keep_all=False, device=device, post_process=False)
        self.detect_size = detect_size

    def faces(self, frames):
        """frames: list of same-size RGB arrays -> list of 224x224 face crops (None if no face)."""
        h, w = frames[0].shape[:2]
        k = min(1.0, self.detect_size / max(h, w))           # detect on a smaller copy = much faster
        small = [Image.fromarray(cv2.resize(f, (int(w * k), int(h * k))) if k < 1 else f) for f in frames]
        boxes, probs = self.mtcnn.detect(small)
        out = []
        for f, b, p in zip(frames, boxes, probs):
            out.append(None if b is None else square_crop(f, b[int(np.argmax(p))] / k))
        return out
