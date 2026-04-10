"""
Build script to package YOLO Training Manager as a standalone .exe
Usage: python build_app.py
"""
import PyInstaller.__main__
import sys
import os

def build():
    app_name = "YOLO Training Manager"

    args = [
        'train_gui.py',
        '--name', app_name,
        '--onedir',
        '--windowed',
        '--noconfirm',
        '--clean',
        # Include pretrained model weights
        '--add-data', 'yolov8n.pt;.',
        '--add-data', 'yolov8n-seg.pt;.',
        '--add-data', 'yolov8n-obb.pt;.',
        # Hidden imports needed by ultralytics/torch
        '--hidden-import', 'ultralytics',
        '--hidden-import', 'torch',
        '--hidden-import', 'torchvision',
        '--hidden-import', 'numpy',
        '--hidden-import', 'PIL',
        '--hidden-import', 'cv2',
        '--hidden-import', 'yaml',
        '--hidden-import', 'tqdm',
        '--hidden-import', 'matplotlib',
        '--hidden-import', 'scipy',
        '--hidden-import', 'pandas',
        '--hidden-import', 'psutil',
        '--hidden-import', 'requests',
        '--hidden-import', 'onnx',
        # Collect all ultralytics data files (configs, yaml, etc.)
        '--collect-all', 'ultralytics',
        # Output directory
        '--distpath', 'publish',
    ]

    print(f"Building {app_name}...")
    print("This may take several minutes...")
    PyInstaller.__main__.run(args)
    print(f"\nDone! App is in: publish/{app_name}/")
    print(f"Run: publish/{app_name}/{app_name}.exe")

if __name__ == '__main__':
    build()
