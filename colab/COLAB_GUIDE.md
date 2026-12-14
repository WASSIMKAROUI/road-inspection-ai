# Training on Google Colab — step by step

Everything in this folder is ready. You need a Google account. Total hands-on time ≈ 10 minutes;
training then runs by itself for roughly **2–3 hours** (estimate for Colab's free T4 GPU).

## Files in this folder

| File | What it is |
|---|---|
| `pothole-mix-yolo.zip` | the prepared dataset (761 MB, 4 340 road images + labels) |
| `train_colab.ipynb` | the notebook that trains both models |

## 1. Upload the dataset to Google Drive (≈ 5–15 min, depends on your internet)

1. Open **drive.google.com**.
2. **New → New folder** → name it exactly: `road-inspection`
3. Open that folder → **New → File upload** → choose `pothole-mix-yolo.zip`.
4. Wait until the upload finishes (bottom-right corner shows ✓).

## 2. Open the notebook in Colab

1. Open **colab.research.google.com** (same Google account).
2. **File → Upload notebook** → choose `train_colab.ipynb`.
3. **Runtime → Change runtime type → Hardware accelerator: T4 GPU → Save.**

## 3. Run it

1. **Runtime → Run all.**
2. A window asks for **access to your Google Drive** → choose your account → **Allow**.
   (The notebook needs it to read the dataset and save the trained models.)
3. The first cell should print `Tesla T4`. If it says no GPU, redo step 2.3.
4. Training starts. You'll see lines like `12/40 ... mAP50 ...` — that's the epoch counter.

**Order:** small model (YOLOv8n-seg, 40 epochs) first, then the larger one (YOLOv8s-seg, 40 epochs).

## 4. While it runs

- **Keep the Colab tab open** and the laptop awake. Free Colab disconnects if the tab sits
  idle too long — click somewhere in the notebook every 30–60 minutes.
- Your laptop does almost nothing during this — it's Google's GPU working.
- **If it disconnects:** nothing is lost (checkpoints are saved on your Drive every epoch).
  Reconnect, run the first **4 code cells** again (GPU, Drive, install, `train` function),
  then run the **last cell** ("If Colab disconnected") with the model name that was interrupted.

## 5. When it's done

1. The "Package the results" cell creates `colab_results.zip` in `MyDrive/road-inspection/`.
2. Download that zip from Google Drive to the laptop (e.g. into `Downloads`).
3. Tell Claude where it is. Claude runs:

```powershell
.venv\Scripts\python scripts\import_colab_results.py "$HOME\Downloads\colab_results.zip"
```

…then evaluates both models on the test images, runs the full video pipeline and the
dashboard, measures speed and makes the figures for the slides.
