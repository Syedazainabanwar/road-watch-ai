# Road Watch AI — Streamlit App

A simple upload app wrapping the detection + severity scoring + database logic
from `Road_Watch_AI.ipynb` (Sections 6, 8, 9) in a usable UI. This is the
"simple upload app" and "database storage for maintenance planning" deliverable
from the project proposal.

## Setup

1. Finish training in the notebook, let Section 4 pick the best model, and
   download its `best.pt` (either from `/content/road_watch_ai/runs/.../weights/best.pt`
   in Colab, or from your Google Drive backup `road_watch_ai_backup/`).
2. Put that file here as:
   ```
   road_watch_app/model/best.pt
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the app:
   ```bash
   streamlit run app.py
   ```
5. Open the URL Streamlit prints (usually `http://localhost:8501`), upload a
   road photo, and see detection boxes, severity score, and a downloadable
   report. Every upload is logged to `road_watch_ai.db` (SQLite) with the same
   schema as the notebook, shown in a "Recent detections" table at the bottom —
   this is the maintenance-planning log your proposal's spec #5 calls for.

## Notes

- The severity formula here is copy-pasted from the notebook's validated
  Section 6 cell. If you tune `SEVERITY_CLASS_WEIGHTS` or `AREA_CAP` after
  looking at your Section 7 validation results, update both files so they stay
  consistent.
- This app is a good thing to screen-record for your demo video: upload 2-3 of
  your unseen test photos live and show the detection → severity → DB-log flow
  working end to end.
