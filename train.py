from ultralytics import YOLO
import os
import torch

def main():
    # 1. Load the Model
    # Upgrading to yolov8s for better feature extraction on small/thin objects like knives
    print("Loading YOLOv8s model for improved accuracy...")
    model = YOLO('yolov8s.pt')

    # Path to data.yaml
    data_path = os.path.join(os.path.dirname(__file__), 'data.yaml')

    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Please ensure it exists.")
        return

    # Check for GPU
    device = '0' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print("WARNING: Training on CPU. This will take a long time. Consider using a GPU (e.g., Google Colab).")
    else:
        print(f"Training on GPU: {torch.cuda.get_device_name(0)}")

    # 2. Train the Model with Optimizations
    print(f"Starting optimized training with data config: {data_path}")
    results = model.train(
        data=data_path,
        epochs=150,            # Increased epochs for better learning on hard classes
        patience=30,           # Early stopping if no improvement for 30 epochs
        imgsz=640,             # Standard image size, keep high for small objects
        batch=16,              # Standard batch size
        name='weapon_det_v2',  # New run name
        device=device,         # Auto-detect GPU or CPU
        
        # --- Aggressive Augmentations specifically for Knives ---
        degrees=45.0,          # Knives are held at various angles
        scale=0.5,             # Simulate smaller/distant knives
        flipud=0.2,            # Sometimes knives are upside down
        fliplr=0.5,            # Left/Right reflections
        hsv_h=0.015,           # Lighting color adjustments
        hsv_s=0.7,             # Saturation adjustments (metallic glare)
        hsv_v=0.4,             # Value adjustments (shadows/highlights)
        mosaic=1.0,            # High mosaic to teach the model complex backgrounds
        mixup=0.2              # Mix images to prevent overfitting on simple backgrounds
    )
    print("Training completed. The best weights are saved in runs/detect/weapon_det_v2/weights/best.pt")

if __name__ == '__main__':
    main()
