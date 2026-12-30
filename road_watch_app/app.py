"""
Road Watch AI - Streamlit demo app.

Wraps the same detection -> severity scoring -> database logic built and
validated in the Road_Watch_AI.ipynb notebook (Sections 6, 8, 9) behind a
simple upload UI, fulfilling the proposal's "simple upload app" and
"database storage for maintenance planning" specs.
"""

import os
import sqlite3
from datetime import datetime
from io import BytesIO

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "model", "best.pt")
DB_PATH = os.path.join(APP_DIR, "road_watch_ai.db")

# Same weights/formula validated in the notebook (Section 6). Keep these two
# files in sync if you tune them after running the severity validation step.
SEVERITY_CLASS_WEIGHTS = {
    "D00": 0.5,  # longitudinal crack
    "D10": 0.5,  # transverse crack
    "D20": 0.8,  # alligator crack
    "D40": 1.0,  # pothole
    "D44": 0.3,  # road-marking/paint defect -- likely not structural, low weight
}
DEFAULT_WEIGHT = 0.5
AREA_CAP = 0.08

st.set_page_config(page_title="Road Watch AI", page_icon="🛣️", layout="wide")


# ---------------------------------------------------------------------------
# Severity scoring (identical logic to the notebook, so results match)
# ---------------------------------------------------------------------------
def detection_severity(class_name, box_area_fraction, confidence):
    class_w = SEVERITY_CLASS_WEIGHTS.get(class_name.upper(), DEFAULT_WEIGHT)
    size_component = min(box_area_fraction / AREA_CAP, 1.0)
    score = class_w * (0.5 + 0.5 * size_component) * confidence
    return float(np.clip(score, 0, 1))


def image_severity(result):
    if len(result.boxes) == 0:
        return 0.0, "Low"
    h, w = result.orig_shape
    scores = []
    for box, cls_id, conf in zip(
        result.boxes.xywh.cpu().numpy(),
        result.boxes.cls.cpu().numpy(),
        result.boxes.conf.cpu().numpy(),
    ):
        bw, bh = box[2], box[3]
        area_fraction = (bw * bh) / (w * h)
        class_name = result.names[int(cls_id)]
        scores.append(detection_severity(class_name, area_fraction, float(conf)))
    worst = max(scores)
    multiplicity_bonus = min(0.1 * (len(scores) - 1), 0.15)
    final = float(np.clip(worst + multiplicity_bonus, 0, 1))
    label = "Low" if final < 0.33 else ("Medium" if final < 0.66 else "High")
    return final, label


# ---------------------------------------------------------------------------
# Database (same schema as the notebook's Section 8, so files are interchangeable)
# ---------------------------------------------------------------------------
def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_name TEXT,
            damage_class TEXT,
            confidence REAL,
            bbox_x1 REAL, bbox_y1 REAL, bbox_x2 REAL, bbox_y2 REAL,
            severity_score REAL,
            severity_label TEXT,
            model_used TEXT,
            created_at TEXT
        )
        """
    )
    conn.commit()
    return conn


def save_detections_to_db(conn, image_name, result, model_name, severity_score, severity_label):
    now = datetime.utcnow().isoformat()
    cur = conn.cursor()
    if len(result.boxes) == 0:
        cur.execute(
            "INSERT INTO detections (image_name, damage_class, confidence, bbox_x1, bbox_y1, "
            "bbox_x2, bbox_y2, severity_score, severity_label, model_used, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (image_name, None, None, None, None, None, None, severity_score, severity_label, model_name, now),
        )
    else:
        for box, cls_id, conf in zip(
            result.boxes.xyxy.cpu().numpy(),
            result.boxes.cls.cpu().numpy(),
            result.boxes.conf.cpu().numpy(),
        ):
            cur.execute(
                "INSERT INTO detections (image_name, damage_class, confidence, bbox_x1, bbox_y1, "
                "bbox_x2, bbox_y2, severity_score, severity_label, model_used, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    image_name,
                    result.names[int(cls_id)],
                    float(conf),
                    float(box[0]), float(box[1]), float(box[2]), float(box[3]),
                    severity_score, severity_label, model_name, now,
                ),
            )
    conn.commit()


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model(path):
    return YOLO(path)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("🛣️ Road Watch AI")
st.caption("Upload a road photo to detect damage, estimate severity, and log it for maintenance planning.")

if not os.path.exists(MODEL_PATH):
    st.error(
        f"No model found at `{MODEL_PATH}`.\n\n"
        "Train YOLOv8n/YOLOv8s in the Road_Watch_AI.ipynb notebook, pick your best model "
        "(Section 4), then copy its `best.pt` into `road_watch_app/model/best.pt` before running this app."
    )
    st.stop()

model = load_model(MODEL_PATH)
conn = get_connection()

with st.sidebar:
    st.header("Settings")
    conf_threshold = st.slider("Detection confidence threshold", 0.01, 0.95, 0.05, 0.01)
    model_label = st.text_input("Model name (logged to DB)", value=os.path.splitext(os.path.basename(MODEL_PATH))[0])
    st.divider()
    st.subheader("Class severity weights")
    st.caption("From the notebook's validated Section 6 formula.")
    st.json(SEVERITY_CLASS_WEIGHTS)

uploaded_file = st.file_uploader("Upload a road photo", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)
    img_array_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

    with st.spinner("Running detection..."):
        results = model.predict(img_array_bgr, conf=conf_threshold, verbose=False)
        result = results[0]

    score, label = image_severity(result)
    annotated = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Original", use_container_width=True)
    with col2:
        st.image(annotated, caption="Detected damage", use_container_width=True)

    severity_color = {"Low": "green", "Medium": "orange", "High": "red"}[label]
    st.markdown(f"### Severity: :{severity_color}[{label}]  (score: {score:.2f})")

    if len(result.boxes) == 0:
        st.info("No damage detected above the confidence threshold.")
        rows = []
    else:
        rows = []
        for box, cls_id, conf in zip(
            result.boxes.xyxy.cpu().numpy(),
            result.boxes.cls.cpu().numpy(),
            result.boxes.conf.cpu().numpy(),
        ):
            rows.append(
                {
                    "class": result.names[int(cls_id)],
                    "confidence": round(float(conf), 3),
                    "bbox": [round(float(v), 1) for v in box],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    save_detections_to_db(conn, uploaded_file.name, result, model_label, score, label)
    st.success("Saved to database for maintenance tracking.")

    # Downloadable report, per the proposal's "downloadable report" spec.
    report_lines = [
        f"Road Watch AI - Detection Report",
        f"Image: {uploaded_file.name}",
        f"Timestamp (UTC): {datetime.utcnow().isoformat()}",
        f"Model: {model_label}",
        f"Overall severity: {label} (score: {score:.2f})",
        "",
        "Detections:",
    ]
    if rows:
        for r in rows:
            report_lines.append(f"  - {r['class']}  confidence={r['confidence']}  bbox={r['bbox']}")
    else:
        report_lines.append("  (none)")
    report_text = "\n".join(report_lines)

    st.download_button(
        "Download report (.txt)",
        data=report_text,
        file_name=f"report_{os.path.splitext(uploaded_file.name)[0]}.txt",
        mime="text/plain",
    )

st.divider()
st.subheader("Recent detections (maintenance log)")
history = pd.read_sql("SELECT * FROM detections ORDER BY id DESC LIMIT 25", conn)
if history.empty:
    st.caption("No detections logged yet. Upload a photo above to get started.")
else:
    st.dataframe(history, use_container_width=True)
