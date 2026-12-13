# AI-Based Early Mastitis Detection in Dairy Cows Using YOLOv8

## Project Overview

This project presents an AI-based system for detecting potential mastitis-related abnormalities in dairy cows using YOLOv8 and Computer Vision.

The system uses object detection to identify cow activities, healthy udders, and potential infection-related conditions from uploaded images.

A Flask-based web dashboard allows users to upload cow images and view AI-generated detection results with confidence scores.

## Objectives

- Detect potential mastitis-related abnormalities in dairy cows.
- Identify healthy and potentially infected udders.
- Monitor different cow activities using object detection.
- Display detection results through a simple web interface.
- Support early screening and livestock health monitoring.

## Technologies Used

- Python
- YOLOv8 (Ultralytics)
- OpenCV
- Flask
- Computer Vision
- HTML and CSS

## Detection Classes

The model supports seven detection classes:

1. Cow Drinking Water
2. Cow Feeding
3. Cow Lying
4. Cow Standing
5. Healthy Udder
6. Lumpy Infected Cow
7. Mastitis Infected Udder

## Project Structure

```text
ai-based-mastitis-detection-yolo/
│
├── models/
│   └── best.pt
│
├── training_results/
│
├── train.py
├── predict.py
├── data.yaml
├── requirements.txt
└── README.md
```

## Model Training

The YOLOv8 model is trained using a custom cow and mastitis detection dataset.

Training configuration:
- Model: YOLOv8n
- Epochs: 100
- Image Size: 640
- Batch Size: 8
- Optimizer: Auto
- Pretrained Weights: Enabled

The trained model is saved as `best.pt`.

## Flask Web Dashboard

The project includes a Flask-based dashboard with the following features:

- Upload cow images.
- Perform AI-based object detection.
- Display annotated prediction images.
- Show detected object names.
- Display confidence scores.
- Show detection statistics.
- Highlight potential abnormality detections.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-GITHUB-USERNAME/ai-based-mastitis-detection-yolo.git
```

### 2. Open the Project Folder

```bash
cd ai-based-mastitis-detection-yolo
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Flask Application

Make sure the trained model is available at:

`models/best.pt`

Then execute:

```bash
python predict.py
```

Open your browser and visit:

`http://127.0.0.1:5000`

Upload a cow image to view the detection results.

## Model Training

To train the model again, download the dataset in YOLO format, configure the dataset path in `train.py`, and execute:

```bash
python train.py
```

## Future Scope

- Improve detection accuracy using larger and more diverse datasets.
- Extend the system to real-time video monitoring.
- Develop a mobile-based monitoring application.
- Integrate IoT-based livestock health monitoring.
- Improve early screening and alert capabilities.

## Important Note

This project is intended for AI-based screening and educational research purposes. Model predictions do not replace professional veterinary examination or diagnosis.

## Author

**Misba Saniya**

Electronics and Communication Engineering

Ballari Institute of Technology and Management

GitHub: https://github.com/MisbaSaniya



