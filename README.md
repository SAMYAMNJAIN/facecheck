# FaceCheck

FaceCheck estimates whether a face in a photo or video is real or manipulated by AI,
and shows which parts of the face influenced the result.

It is a student project about face-swap deepfakes, built with PyTorch, FastAPI and plain JavaScript.

## What it does

- Upload a photo or a video and get the probability that the face is manipulated.
- Compare the face with a Grad-CAM heatmap of the regions the model looked at.
- For videos, 16 frames are checked and averaged, and a chart shows the score of each frame.

## Results

Tested on 114 validation videos from Celeb-DF v2. The model was trained on 486 other videos.

| Measure | Score |
|---|---|
| AUC per video | 0.923 |
| AUC per frame | 0.868 |
| Accuracy per frame | 75.8% |
| F1 per frame | 0.711 |
| Real faces recognised as real | 84.5% |
| Fake faces recognised as fake | 65.4% |

![ROC curve, confusion matrix and accuracy by category](models/results.png)

An AUC of 0.5 is guessing and 1.0 is perfect. The scores per video are higher because
averaging several frames evens out single mistakes.

**The split is by person, not by frame.** All videos of one Celeb-DF celebrity are either in
training or in validation. With a random split, almost identical frames would be in both, and
the scores would look better than they are.

## How it works

1. **Frames:** take 5 evenly spaced frames from each training video.
2. **Face:** MTCNN finds the face. It is cropped with a 30% margin, because face swaps often leave
   traces at the edge of the face.
3. **Model:** EfficientNet-B0, pretrained on ImageNet, gives the probability that the face is fake.
4. **Training:** weighted binary cross-entropy, AdamW, a one-cycle learning rate, and random crops,
   flips, colour changes and blur. The epoch with the best validation AUC is kept.
5. **Explanation:** Grad-CAM marks the regions that influenced the decision most.

## Run it

You need Python 3.12. These commands are for Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install facenet-pytorch --no-deps
```

The dataset and the trained model are not included. Request
[Celeb-DF v2](https://github.com/yuezunli/celeb-deepfakeforensics) from its authors, put the real
videos in `data/real` and the fake ones in `data/fake`, then train the model and start the website:

```powershell
.\.venv\Scripts\python.exe step1_extract_faces.py
.\.venv\Scripts\python.exe step2_train.py
.\.venv\Scripts\python.exe -m uvicorn app:app --port 8000
```

Open <http://localhost:8000>.

## Files

| File | Purpose |
|---|---|
| `config.py` | All settings |
| `faceutils.py` | Reads videos and crops faces |
| `step1_extract_faces.py` | Makes the training images |
| `step2_train.py` | Trains and tests the model |
| `app.py` | Backend of the website |
| `static/index.html` | The website |

## Limits

- It misses about one in three fake frames, so a "real" result is not proof.
- It was trained on face swaps. Faces made completely by AI are a different problem.
- The best epoch was chosen on the same validation videos that the scores come from, so the scores
  may be slightly too good. A separate test set would show this.
- Grad-CAM shows where the model looked, not which pixels were edited.
- Do not use it to make decisions about real people.
