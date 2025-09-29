#!/bin/bash
# Bash script to run the integrated YOLO app from the build folder

# Navigate to the build folder
cd build || { echo "Build folder not found!"; exit 1; }

# Path to the executable (inside build folder)
APP_PATH="./integrated_app"
# Path to the YOLO model (relative to the project root)
MODEL_PATH="../YoloV8-NPU_Obj_detection/rk3568/yolov8n.rknn"

# Run the application
$APP_PATH $MODEL_PATH

