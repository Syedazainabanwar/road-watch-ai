# Road Watch AI

Road damage detection + severity estimation, built for the AI Bootcamp Cohort 19 final project.

## What this is

Trains and compares two YOLOv8 models (nano and small) on a road-damage dataset
(RDD2022 classes: longitudinal crack, transverse crack, alligator crack,
pothole), tests them on a genuinely out-of-distribution set of real Pakistani
road photos, estimates damage severity (Low/Medium/High) from detection type +
image coverage, and validates that severity score against manually-labeled
ground truth. A Streamlit app wraps the trained model in a simple upload UI
with database logging for maintenance planning.

## Contents

- **`Road_Watch_AI.ipynb`** — the full pipeline: dataset setup, training both
  models, comparison, testing on unseen data, error analysis, severity scoring,
  severity validation (accuracy + confusion matrix against manual labels),
  database storage, and an end-to-end demo cell. Every step has a markdown
  cell above it explaining why it's there. Run in Google Colab (GPU runtime).
- **`road_watch_app/`** — Streamlit app: upload a road photo, see detections +
  severity, log results to a database. See its own `README.md` to run it.

## Running the notebook

1. Open `Road_Watch_AI.ipynb` in Google Colab.
2. Runtime → Change runtime type → GPU (T4).
3. Get a free Roboflow API key (roboflow.com → Settings → Roboflow API) and
   paste it into the dataset cell in place of `PASTE_YOUR_API_KEY_HERE`.
4. Run cells top to bottom.

## Novelty vs. a basic detection project

- Controlled, fair comparison of two model sizes on identical data/seed.
- Testing on a second, independently-sourced image set the model never trained
  on — not just the dataset's own held-out split.
- A severity score that is explicitly validated against human judgment via a
  confusion matrix, not just asserted.
- Explicit error analysis on failure cases (low-confidence/empty detections).

See the notebook's final sections for full discussion of limitations and
future work.
