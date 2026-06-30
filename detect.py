import cv2
import math
import os
import time
import torch
from ultralytics import YOLO

# Try to import playsound for alarm, otherwise mock it
try:
    from playsound import playsound
    SOUND_AVAILABLE = True
except ImportError:
    SOUND_AVAILABLE = False
    print("playsound library not found. Alarm sound will be disabled.")

def main():
    # 1. Load the Model
    # Try loading custom best.pt (from weapon_det_v2 first, then older, then fallback)
    weights_path_v2 = os.path.join("runs", "detect", "weapon_det_v2", "weights", "best.pt")
    weights_path_v1 = os.path.join("runs", "detect", "weapon_det", "weights", "best.pt")
    
    if os.path.exists(weights_path_v2):
        print(f"Loading custom model from {weights_path_v2}")
        model = YOLO(weights_path_v2)
        weights_path = weights_path_v2
    elif os.path.exists(weights_path_v1):
        print(f"Loading custom model from {weights_path_v1}")
        model = YOLO(weights_path_v1)
        weights_path = weights_path_v1
    elif os.path.exists(os.path.join("weights", "best.pt")):
        weights_path = os.path.join("weights", "best.pt")
        print(f"Loading custom model from {weights_path}")
        model = YOLO(weights_path)
    else:
        print(f"Warning: Custom weights not found.")
        print("Fallback: Loading standard yolov8s.pt model. This will detect standard COCO objects, not necessarily specific weapons accurately.")
        model = YOLO("yolov8s.pt")
        weights_path = "yolov8s.pt"
    
    # Optional mapping for custom classes if standard model is used
    weapon_classes = ["pistol", "revolver", "rifle", "shotgun", "knife"]
    
    # Set custom class names
    classNames = model.names if hasattr(model, 'names') and model.names else {0: 'Unknown'}

    # 2. Open Webcam
    print("Opening webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Variables for FPS calculation
    prev_time = 0

    # Variables for alarming
    alarm_interval = 3
    last_alarm_time = 0

    # Optimize inference if GPU is available
    device = '0' if torch.cuda.is_available() else 'cpu'
    half_precision = True if device == '0' else False

    print(f"Starting detection on device: {device}. Press 'Q' to quit.")

    while True:
        success, img = cap.read()
        if not success:
            print("Failed to read frame from webcam.")
            break

        # 3. Perform Inference with optimized thresholds for knives
        # conf=0.35: Lower threshold to catch partially occluded/small knives
        # iou=0.45: Adjust NMS to remove duplicate overlapping boxes better
        # imgsz=640: Force resolution
        # half=half_precision: Use FP16 for speed boost on GPU
        results = model(
            img, 
            stream=True, 
            verbose=False, 
            conf=0.35, 
            iou=0.45, 
            imgsz=640, 
            half=half_precision,
            device=device
        )

        # 4. Process Results
        for r in results:
            boxes = r.boxes
            for box in boxes:
                # Class ID and Name
                cls = int(box.cls[0])
                class_name = classNames.get(cls, "Unknown")
                
                # Confidence
                conf = math.ceil((box.conf[0] * 100)) / 100
                
                # Assume it's a weapon if we are using the custom model
                is_weapon = False
                if "weapon_det" in weights_path or class_name.lower() in weapon_classes or (class_name == "knife"):
                    is_weapon = True
                
                if is_weapon:
                    # Bounding Box (int directly from tensor for speed)
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    # Draw Red Box
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)

                    # Draw Label
                    label = f"{class_name} {conf*100:.0f}%"
                    t_size = cv2.getTextSize(label, 0, fontScale=1, thickness=2)[0]
                    c2 = x1 + t_size[0], y1 - t_size[1] - 3
                    
                    cv2.rectangle(img, (x1, y1), c2, (0, 0, 255), -1, cv2.LINE_AA)  # filled
                    cv2.putText(img, label, (x1, y1 - 2), 0, 1, [255,255,255], thickness=2, lineType=cv2.LINE_AA)
                    
                    # Alarm Logic
                    current_time = time.time()
                    if SOUND_AVAILABLE and (current_time - last_alarm_time > alarm_interval):
                        if os.path.exists("alarm.wav"):
                            print(f"ALARM! Detected {class_name}")
                            # playsound("alarm.wav", block=False)
                        last_alarm_time = current_time

        # 5. FPS Calculation
        current_time = time.time()
        fps = 1 / (current_time - prev_time) if prev_time > 0 else 0
        prev_time = current_time
        
        cv2.putText(img, f"FPS: {int(fps)}", (img.shape[1] - 150, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2, cv2.LINE_AA)

        # 6. Show Image
        cv2.imshow("Weapon Detection System", img)

        # 7. Quit on 'Q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Clean up
    cap.release()
    cv2.destroyAllWindows()
    print("Application closed.")

if __name__ == '__main__':
    main()
