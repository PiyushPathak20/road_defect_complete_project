import base64
import io
import os
import sys
from pathlib import Path
from typing import Any

import mysql.connector
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from PIL import Image, ImageDraw
from torchvision import transforms
from ultralytics import YOLO


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from cnn_model import SeverityCNN


app = FastAPI(
    title="Road Defect Detection API",
    version="1.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

YOLO_PATH = (
    ROOT
    / "runs"
    / "detect"
    / "rdd2022_continue"
    / "weights"
    / "best.pt"
)

CNN_PATH = ROOT / "models" / "severity_cnn.pt"

# Experimental threshold. Validate this on your dataset
# before reporting it as a reliable severity threshold.
HIGH_SEVERITY_THRESHOLD = 0.30

YOLO_CONFIDENCE = 0.25
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ),
])

yolo_model = None
cnn_model = None
cnn_classes = []


# ==================================================
# 2. MYSQL CONNECTION
# ==================================================

def get_db_connection():
    """Connect to the existing MySQL database."""

    password = os.getenv("ROAD_DB_PASSWORD")

    if not password:
        raise HTTPException(
            status_code=503,
            detail=(
                "ROAD_DB_PASSWORD is not set. "
                "Set it in the backend terminal before starting the API."
            ),
        )

    try:
        connection = mysql.connector.connect(
            host=os.getenv("ROAD_DB_HOST", "127.0.0.1"),
            port=int(os.getenv("ROAD_DB_PORT", "3306")),
            user=os.getenv("ROAD_DB_USER", "root"),
            password=password,
            database=os.getenv("ROAD_DB_NAME", "road_defect_db"),
            connection_timeout=5,
        )
        return connection

    except mysql.connector.Error as exc:
        raise HTTPException(
            status_code=503,
            detail=f"MySQL connection failed: {exc}",
        ) from exc


# ==================================================
# 3. REPORT INPUT VALIDATION
# ==================================================

class ReportInput(BaseModel):
    defect_type: str = Field(min_length=1, max_length=100)
    severity: str = Field(min_length=1, max_length=20)
    detection_confidence: float = Field(ge=0, le=1)
    severity_confidence: float = Field(ge=0, le=1)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    image_path: str | None = None


# ==================================================
# 4. SAVE A REPORT
# POST /api/reports
# ==================================================

@app.post("/api/reports", status_code=201)
def create_report(report: ReportInput):

    severity = report.severity.strip().lower()

    if severity not in {"high", "low"}:
        raise HTTPException(
            status_code=400,
            detail="Severity must be 'high' or 'low'.",
        )

    if not report.defect_type.strip():
        raise HTTPException(
            status_code=400,
            detail="Defect type cannot be empty.",
        )

    connection = None
    cursor = None

    try:
        connection = get_db_connection()
        cursor = connection.cursor()

        cursor.execute(
            """
            INSERT INTO road_issues (
                defect_type,
                severity,
                detection_confidence,
                severity_confidence,
                latitude,
                longitude,
                image_path
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (
                report.defect_type.strip(),
                severity,
                report.detection_confidence,
                report.severity_confidence,
                report.latitude,
                report.longitude,
                report.image_path,
            ),
        )

        connection.commit()

        return {
            "message": "Report saved successfully.",
            "id": cursor.lastrowid,
        }

    except HTTPException:
        if connection and connection.is_connected():
            connection.rollback()
        raise

    except mysql.connector.Error as exc:
        if connection and connection.is_connected():
            connection.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"MySQL report save failed: {exc}",
        ) from exc

    finally:
        if cursor:
            cursor.close()

        if connection and connection.is_connected():
            connection.close()


# ==================================================
# 5. GET ALL REPORTS
# GET /api/reports
# ==================================================

@app.get("/api/reports")
def get_reports():

    connection = None
    cursor = None

    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)

        cursor.execute(
            """
            SELECT
                id,
                defect_type,
                severity,
                detection_confidence,
                severity_confidence,
                latitude,
                longitude,
                image_path,
                status,
                report_count,
                created_at
            FROM road_issues
            ORDER BY id DESC
            """
        )

        reports = cursor.fetchall()

        # Convert database values to JSON-compatible values.
        for report in reports:

            if report.get("created_at") is not None:
                report["created_at"] = (
                    report["created_at"].isoformat()
                )

            for key in (
                "detection_confidence",
                "severity_confidence",
                "latitude",
                "longitude",
            ):
                if report.get(key) is not None:
                    report[key] = float(report[key])

        return reports

    except HTTPException:
        raise

    except mysql.connector.Error as exc:
        raise HTTPException(
            status_code=500,
            detail=f"MySQL report retrieval failed: {exc}",
        ) from exc

    finally:
        if cursor:
            cursor.close()

        if connection and connection.is_connected():
            connection.close()


# ==================================================
# 6. DASHBOARD STATISTICS
# GET /api/reports/stats
# ==================================================

@app.get("/api/reports/stats")
def get_report_stats():

    connection = None
    cursor = None

    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)

        cursor.execute(
            """
            SELECT
                COUNT(*) AS total_reports,

                COALESCE(
                    SUM(
                        CASE
                            WHEN LOWER(severity) = 'high'
                            THEN 1
                            ELSE 0
                        END
                    ),
                    0
                ) AS high_reports,

                COALESCE(
                    SUM(
                        CASE
                            WHEN LOWER(severity) = 'low'
                            THEN 1
                            ELSE 0
                        END
                    ),
                    0
                ) AS low_reports

            FROM road_issues
            """
        )

        stats = cursor.fetchone()

        return {
            "total_reports": int(stats["total_reports"]),
            "high_reports": int(stats["high_reports"]),
            "low_reports": int(stats["low_reports"]),
        }

    except HTTPException:
        raise

    except mysql.connector.Error as exc:
        raise HTTPException(
            status_code=500,
            detail=f"MySQL statistics query failed: {exc}",
        ) from exc

    finally:
        if cursor:
            cursor.close()

        if connection and connection.is_connected():
            connection.close()


# ==================================================
# END OF PART 1
# Continue with Part 2 below this line.
# ==================================================
# ==================================================
# 7. LOAD YOLO AND CNN MODELS
# ==================================================

def load_models():
    global yolo_model, cnn_model, cnn_classes

    if not YOLO_PATH.is_file():
        raise FileNotFoundError(
            f"YOLO weights not found: {YOLO_PATH}"
        )

    if not CNN_PATH.is_file():
        raise FileNotFoundError(
            f"CNN weights not found: {CNN_PATH}"
        )

    # Load YOLO only once.
    if yolo_model is None:
        yolo_model = YOLO(str(YOLO_PATH))

    # Load CNN only once.
    if cnn_model is None:
        checkpoint = torch.load(
            CNN_PATH,
            map_location=DEVICE,
            weights_only=False,
        )

        cnn_classes = checkpoint.get("classes", [])

        if set(cnn_classes) != {"high", "low"}:
            raise ValueError(
                "CNN checkpoint must contain exactly "
                "'high' and 'low'. "
                f"Found: {cnn_classes}"
            )

        cnn_model = SeverityCNN(
            num_classes=len(cnn_classes)
        ).to(DEVICE)

        cnn_model.load_state_dict(
            checkpoint["state_dict"]
        )

        cnn_model.eval()


# ==================================================
# 8. HEALTH CHECK
# GET /api/health
# ==================================================

@app.get("/api/health")
def health():

    return {
        "status": "ok",
        "device": str(DEVICE),
        "cuda_available": torch.cuda.is_available(),
        "yolo_model_exists": YOLO_PATH.is_file(),
        "cnn_model_exists": CNN_PATH.is_file(),
        "yolo_model_loaded": yolo_model is not None,
        "cnn_model_loaded": cnn_model is not None,
        "cnn_classes": cnn_classes,
        "high_severity_threshold": HIGH_SEVERITY_THRESHOLD,
    }

# ==================================================
# END OF PART 2
# Continue with Part 3 below this line.
# ==================================================
# ==================================================
# 9. IMAGE PREDICTION
# POST /api/predict
# ==================================================

@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...)
) -> dict[str, Any]:

    # Validate the uploaded file.
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Please select an image.",
        )

    if (
        file.content_type
        and not file.content_type.startswith("image/")
    ):
        raise HTTPException(
            status_code=400,
            detail="Please upload an image file.",
        )

    raw = await file.read(MAX_UPLOAD_BYTES + 1)

    if not raw:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 15 MB.",
        )

    # Read the image.
    try:
        image = Image.open(
            io.BytesIO(raw)
        ).convert("RGB")

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file could not be read as an image.",
        ) from exc

    finally:
        await file.close()

    try:
        # Load the models when the first prediction is requested.
        load_models()

        original_image = image.copy()

        # Run YOLO object detection.
        prediction = yolo_model.predict(
            source=np.asarray(original_image),
            conf=YOLO_CONFIDENCE,
            verbose=False,
            device=str(DEVICE),
        )[0]

        draw = ImageDraw.Draw(image)
        detections = []

        high_index = cnn_classes.index("high")
        low_index = cnn_classes.index("low")

        # Bounding-box colours (RGB).
        defect_colours = {
            "pothole": (235, 48, 48),
            "longitudinal crack": (40, 120, 255),
            "transverse crack": (255, 149, 0),
            "alligator crack": (179, 77, 255),
            "other corruption": (0, 168, 120),
        }

        # Classify the severity of each detected defect.
        with torch.no_grad():

            for box in prediction.boxes:

                x1, y1, x2, y2 = [
                    int(value)
                    for value in box.xyxy[0].tolist()
                ]

                # Keep coordinates inside the image.
                x1 = max(0, min(x1, image.width - 1))
                x2 = max(0, min(x2, image.width))
                y1 = max(0, min(y1, image.height - 1))
                y2 = max(0, min(y2, image.height))

                if x2 - x1 < 4 or y2 - y1 < 4:
                    continue

                # Crop the detected defect for CNN classification.
                crop = original_image.crop(
                    (x1, y1, x2, y2)
                )

                input_tensor = IMAGE_TRANSFORM(
                    crop
                ).unsqueeze(0).to(DEVICE)

                logits = cnn_model(input_tensor)

                probabilities = torch.softmax(
                    logits,
                    dim=1,
                )[0]

                high_probability = float(
                    probabilities[high_index].item()
                )

                low_probability = float(
                    probabilities[low_index].item()
                )

                # Experimental severity threshold.
                if high_probability >= HIGH_SEVERITY_THRESHOLD:
                    severity = "high"
                    severity_confidence = high_probability
                else:
                    severity = "low"
                    severity_confidence = low_probability

                # Get the YOLO class and confidence.
                class_id = int(box.cls[0].item())

                defect_name = prediction.names.get(
                    class_id,
                    str(class_id),
                )

                detection_confidence = float(
                    box.conf[0].item()
                )

                label = (
                    f"{defect_name} "
                    f"{detection_confidence:.2f} | "
                    f"{severity.upper()} "
                    f"{severity_confidence:.2f}"
                )

                box_colour = defect_colours.get(
                    str(defect_name).strip().lower(),
                    (255, 255, 0),
                )

                # Draw the bounding box.
                line_width = max(
                    4,
                    image.width // 250,
                )

                draw.rectangle(
                    (x1, y1, x2, y2),
                    outline=box_colour,
                    width=line_width,
                )

                # Draw a background behind the label.
                text_y = max(0, y1 - 24)

                label_width = min(
                    image.width - x1,
                    max(150, len(label) * 7),
                )

                label_height = 22

                draw.rectangle(
                    (
                        x1,
                        text_y,
                        x1 + label_width,
                        min(
                            image.height,
                            text_y + label_height,
                        ),
                    ),
                    fill=box_colour,
                )

                draw.text(
                    (x1 + 4, text_y + 3),
                    label,
                    fill=(255, 255, 255),
                )

                # Add detection details to the API response.
                detections.append({
                    "defect": defect_name,
                    "detection_confidence": round(
                        detection_confidence,
                        4,
                    ),
                    "severity": severity,
                    "severity_confidence": round(
                        severity_confidence,
                        4,
                    ),
                    "high_probability": round(
                        high_probability,
                        4,
                    ),
                    "low_probability": round(
                        low_probability,
                        4,
                    ),
                    "bbox_xyxy": [
                        x1,
                        y1,
                        x2,
                        y2,
                    ],
                })

        # Convert the annotated image to Base64.
        output = io.BytesIO()

        image.save(
            output,
            format="JPEG",
            quality=90,
        )

        image_base64 = base64.b64encode(
            output.getvalue()
        ).decode("ascii")

        return {
            "filename": file.filename,
            "count": len(detections),
            "detections": detections,
            "image_base64": image_base64,
            "device": str(DEVICE),
            "threshold_used": HIGH_SEVERITY_THRESHOLD,
            "note": (
                "Severity is an experimental binary CNN prediction. "
                "The 0.30 threshold is not yet calibrated on validation "
                "data. Predictions are not a safety certification."
            ),
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {exc}",
        ) from exc