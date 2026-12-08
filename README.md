# Road Infrastructure Defect Detection Using Computer Vision

A two-model academic prototype:
1. YOLO26n detects road-defect regions (uses your existing `best.pt`).
2. A CNN classifies each detected crop as **Low** or **High** severity using Attain WS_V1.0 severity-labelled annotations.
3. A FastAPI backend serves predictions to a React/Vite web interface.

> Important: Attain WS_V1.0 has 16 combined defect/severity classes. This project maps those class IDs to binary severity labels based on the supplied YAML. It does not invent Medium labels. The Attain crops and your YOLO model use somewhat different class taxonomies, so evaluate results on your own road images before claiming real-world performance.

## Dataset paths from your computer
Attain annotations folder:
`D:\Vegamovies\Attain\Attain\Attain_SMP_WS_V1.0\Labels`

Attain images folder:
`D:\Vegamovies\Attain\Attain\Attain_SMP_WS_V1.0\Images`

Your YOLO dataset:
`D:\Vegamovies\dataset sample\yolo_dataset\data.yaml`

Do not overwrite or move your original datasets.

## 1. Environment (Windows / PyCharm)
Use Python 3.11 in a virtual environment. From this project's root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PyTorch CUDA support is not installed correctly, follow the official PyTorch selector for your CUDA setup. CPU inference also works but is slower.

## 2. Put your existing YOLO model here
Copy the trained model file `best.pt` from your YOLO run into:
`models/road_defect_best.pt`

For example, your run may have saved it under `runs\detect\runs\detect\road_defect_model\weights\best.pt`. Use the actual path shown in PyCharm.

## 3. Convert Attain labels to CNN crops
Run from the project root (adjust paths if your folders differ):

```powershell
python scripts/prepare_attain_crops.py --images "D:\Vegamovies\Attain\Attain\Attain_SMP_WS_V1.0\Images" --labels "D:\Vegamovies\Attain\Attain\Attain_SMP_WS_V1.0\Labels" --output "data\cnn_severity"
```

The script supports YOLO bounding-box lines (`class x_center y_center width height`) and polygon lines (`class x1 y1 x2 y2 ...`). It maps Attain IDs from the YAML to `low` or `high`, crops each labelled defect, and groups all crops from the same source image into the same split to reduce leakage. It writes a conversion report.

Expected output:
```text
data/cnn_severity/
  train/low/ ...
  train/high/ ...
  val/low/ ...
  val/high/ ...
  test/low/ ...
  test/high/ ...
  conversion_report.json
```

If the converter says it found zero images, inspect image extensions and the supplied `--images` path. The images and labels must share the same filename stem (for example `image_000001.jpg` and `image_000001.txt`).

## 4. Train the CNN
```powershell
python scripts/train_cnn.py --data data/cnn_severity --epochs 15 --batch-size 16
```

It saves `models/severity_cnn.pt` and `models/severity_classes.json`, plus a training history CSV. Do not report accuracy until you have run the test evaluation.

## 5. Evaluate the CNN
```powershell
python scripts/evaluate_cnn.py --data data/cnn_severity --weights models/severity_cnn.pt
```

## 6. Test the integrated pipeline on one image
```powershell
python scripts/predict_image.py --image "D:\path\to\road_image.jpg" --yolo models/road_defect_best.pt --cnn models/severity_cnn.pt --output results/integrated_result.jpg
```

The YOLO model detects defect types; the CNN labels each detection Low or High. A confidence score is not the same as accuracy.

## 7. Run the web application
Terminal 1, project root:
```powershell
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

Terminal 2:
```powershell
cd frontend
npm install
npm run dev
```
Open the local URL Vite prints (normally `http://localhost:5173`). The API must be running and both model files must exist.

## Current limitations
- This is a research/academic prototype, not a certified road-safety system.
- Attain's labels cover 16 categories and have inconsistent capitalization for class ID 2 (`Alligator crack - low`); the converter normalizes it to Low.
- Some categories have only Low labels. That is preserved as the dataset defines it; no artificial High samples are created.
- Attain's `Linear crack` labels are not identical to your model's longitudinal/transverse crack taxonomy.
- Binary severity only: this build uses Low/High because the supplied WS_V1.0 YAML contains those labels, not Medium.
- Small dataset / domain differences can reduce generalization. Report measured test metrics and limitations honestly.

## Attain class-ID mapping used
0 High; 1 Low; 2 Low; 3 Low; 4 High; 5 Low; 6 High; 7 Low; 8 High; 9 Low; 10 Low; 11 High; 12 Low; 13 Low; 14 High; 15 Low.

## Project layout
- `scripts/prepare_attain_crops.py`: annotation-to-crop conversion
- `scripts/train_cnn.py`: CNN training
- `scripts/evaluate_cnn.py`: test metrics and confusion matrix
- `scripts/predict_image.py`: YOLO + CNN inference
- `backend/app.py`: FastAPI upload/prediction API
- `frontend/`: React web application
- `docs/PROJECT_DOCUMENTATION.md`: report and viva notes

## Dataset attribution
Attain dataset: Rezaeimanesh et al. (2025), “Attain”, Mendeley Data, Version 1, DOI: 10.17632/nykrzdm74f.1, licensed CC BY 4.0. Retain attribution and the dataset's license notice when redistributing derived materials.
