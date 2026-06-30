# AI Weapon Detection System

A complete, production-ready real-time AI weapon detection system using Python, YOLOv8, and OpenCV.

## Features
- Real-time webcam streaming and inference using YOLOv8.
- Detects weapons such as pistols, revolvers, rifles, shotguns, and knives.
- Displays bounding boxes, class names, confidence percentages, and an FPS counter.
- Dynamic alerts: Shows "WEAPON DETECTED" (Red) or "No Weapon Detected" (Green).
- Auto-saves screenshots of detected weapons.
- Maintains a detection log (`detection_log.csv`) with timestamps.
- (Optional) Plays an alarm sound when a weapon is detected (Requires `alarm.wav`).

## Folder Structure
```text
Weapon-Detection/
│
├── dataset/            # Place your dataset here
├── runs/               # YOLOv8 training outputs and weights
├── weights/            # Put custom weights here if moved from runs/
├── data.yaml           # Dataset configuration file
├── detect.py           # Real-time inference script
├── train.py            # Model training script
├── requirements.txt    # Project dependencies
└── README.md           # Project documentation
```

## Installation

1. **Install Python 3.11+** if not already installed.
2. **Clone or Download** this project to your machine.
3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Dataset Preparation (Roboflow)

To train a custom weapon detection model, you need a dataset:
1. Go to [Roboflow Universe](https://universe.roboflow.com/) and search for "Weapon Detection" or "Gun Detection".
2. Download a dataset in **YOLOv8** format.
3. Extract the downloaded dataset into the `dataset/` folder of this project. It should look like this:
   ```text
   dataset/
   ├── images/
   │   ├── train/
   │   ├── val/
   ├── labels/
   │   ├── train/
   │   ├── val/
   ```
4. Verify that `data.yaml` correctly points to your `dataset/` folder and the class names match your dataset.

## Training the Model

Once your dataset is ready, you can train the model:
```bash
python train.py
```
This will start the YOLOv8 training process. The best weights will be saved automatically in `runs/detect/weapon_det/weights/best.pt`.

## Running Live Detection

To start the real-time webcam weapon detection system:
```bash
python detect.py
```
- The script will automatically load the custom `best.pt` weights if found. If not, it falls back to the standard `yolov8n.pt`.
- Press **'Q'** to exit the application.
- Check the `screenshots/` directory for saved images of detections and `detection_log.csv` for the log.

## Optional: Alarm Sound
To enable the alarm sound, place an audio file named `alarm.wav` in the root folder. The `playsound` library will trigger it upon detection.
