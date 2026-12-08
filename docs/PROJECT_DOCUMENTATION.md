# Road Infrastructure Defect Detection Using Computer Vision

## 1. Abstract
This project is an academic computer-vision prototype for detecting road-surface defects and estimating their severity from images. It combines YOLO26n object detection with a CNN severity classifier and a web interface. YOLO26n identifies a defect class and bounding box. The detected region is cropped and passed to a CNN trained on Attain WS_V1.0 annotations to predict Low or High severity. A FastAPI backend exposes the inference pipeline, while a React/Vite frontend lets a user upload an image and inspect results.

## 2. Problem statement
Road defects such as cracks and potholes can affect ride quality and road safety. Manual inspection is time-consuming and may not provide consistent digital records. This prototype explores automatic image-based defect localization and severity estimation.

## 3. Objectives
- Detect visible road defects with YOLO26n.
- Use annotated defect regions to train a CNN for binary Low/High severity classification.
- Combine the models into one prediction pipeline.
- Provide an accessible browser-based image upload and result view.
- Evaluate each model with held-out data and document limitations honestly.

## 4. System architecture
1. User uploads a road image in React.
2. FastAPI receives the image.
3. YOLO26n predicts defect labels, confidence scores and bounding boxes.
4. Each bounding box is cropped from the image.
5. The CNN classifies the crop as Low or High.
6. The API returns detections and an annotated image.
7. React displays the image, classes and confidence scores.

## 5. Datasets
### YOLO dataset
The user's existing road-damage sample is stored separately at `D:\Vegamovies\dataset sample`. The previously trained YOLO26n weights should be copied from the actual training run into `models/road_defect_best.pt`. The project does not include or replace the user's original dataset or trained weights.

### CNN severity dataset: Attain WS_V1.0
The supplied `Attain_SMP_WS_V1.0_data.yaml` defines 16 combined defect/severity classes:

| ID | Class | CNN label |
|---:|---|---|
| 0 | Alligator crack - High | high |
| 1 | Alligator crack - Low | low |
| 2 | Alligator crack - low | low |
| 3 | Block crack - Low | low |
| 4 | Faded marking - High | high |
| 5 | Faded marking - Low | low |
| 6 | Linear crack - High | high |
| 7 | Linear crack - Low | low |
| 8 | Manhole - High | high |
| 9 | Manhole - Low | low |
| 10 | Patch - Low | low |
| 11 | Pothole - High | high |
| 12 | Pothole - Low | low |
| 13 | Raveling - Low | low |
| 14 | Weathering - High | high |
| 15 | Weathering - Low | low |

The capitalization variant in class ID 2 is normalized to Low. Classes that only have Low annotations remain Low; no artificial High labels are created. The annotation text sample supplied by the user had lines with class ID and four normalized coordinates, consistent with YOLO bounding boxes. The conversion script also supports polygon coordinate lines in case other annotations contain polygons. Check the generated report to verify the actual annotation format and crop counts.

## 6. Data preparation
Run `scripts/prepare_attain_crops.py` with the actual `Images` and `Labels` paths. It matches images and labels by filename stem, converts each annotated object to a crop, maps the combined class ID to Low/High, and splits by source image into train/validation/test so crops from the same original image do not cross splits. Review `data/cnn_severity/conversion_report.json` before training.

## 7. CNN model
The compact CNN uses convolution, batch normalization, ReLU, max pooling and adaptive average pooling, followed by a dense classifier. Input images are resized to 224×224 and normalized using ImageNet channel statistics. Training uses AdamW and cross-entropy loss. The saved checkpoint contains the learned weights and class order.

## 8. YOLO model
YOLO26n is a lightweight object detector. The project supports using the user's existing trained `best.pt`; optional YOLO training and evaluation scripts are included. Existing model performance should be measured on held-out images, and a single example detection is not evidence of overall accuracy.

## 9. Web application
- Frontend: React + Vite
- Backend: FastAPI
- Object detection: Ultralytics YOLO
- Severity classifier: PyTorch CNN
- API: `GET /api/health`, `POST /api/predict`

## 10. Run sequence
1. Create a Python 3.11 environment and install `requirements.txt`.
2. Copy the existing YOLO `best.pt` to `models/road_defect_best.pt`.
3. Convert Attain labels to CNN crops.
4. Train the CNN.
5. Evaluate the CNN on the held-out test split.
6. Test integrated inference on a road image.
7. Run FastAPI and React.

Commands are documented in the root `README.md`.

## 11. Evaluation
For YOLO, report precision, recall, mAP@0.5 and mAP@0.5:0.95 from held-out validation. For the CNN, report test accuracy, per-class precision/recall/F1 and the confusion matrix. Do not invent results before training and evaluation. Confidence is the model's estimated score for a prediction, not dataset-level accuracy.

## 12. Limitations and ethical use
- The CNN outputs Low/High only because the supplied WS_V1.0 class list provides those severity labels; it does not predict Medium.
- Attain and the user's YOLO dataset use different defect taxonomies and may differ in camera viewpoint, lighting and road conditions. The integrated pipeline must be tested on representative local road images.
- Some Attain categories have only Low examples. This can create class imbalance and limits what the CNN can learn for those defect types.
- Severity confidence is not a professional road inspection. Do not use the prototype as the sole basis for road closure, repair priority or safety decisions.
- A production version would need more diverse annotated data, GPS/database support, user authentication, audit logging, deployment hardening and expert validation.

## 13. Viva questions and short answers
**What is YOLO?** A real-time object-detection model that predicts object classes and bounding boxes in one pass.

**Why use a CNN after YOLO?** YOLO localizes the defect; the CNN performs a separate binary severity classification on the cropped region.

**What is a bounding box?** A rectangle locating the detected object in an image.

**Why split by source image?** It reduces leakage where crops from one original image might otherwise appear in both training and testing.

**What does confidence mean?** A model score for a particular prediction; it is not the same as overall accuracy.

**Why only Low and High?** Those are the severity labels in the provided WS_V1.0 class list. No Medium labels are added artificially.

**What are the main limitations?** Limited dataset size, class imbalance, taxonomy mismatch between datasets and differences between training images and real-world deployment images.
