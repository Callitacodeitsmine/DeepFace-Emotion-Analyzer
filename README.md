# DeepFace Emotion Analyzer

A Python script that loads a face image using **OpenCV**, previews it in RGB via **Matplotlib**, and predicts facial emotions using **DeepFace**.

## Features
- **Configurable Image Input:** Set `IMAGE_PATH` to point to any local image file.
- **Accurate Color Preview:** Converts OpenCV BGR frames to RGB before plotting with Matplotlib.
- **Input Validation:** Checks that the file exists and decodes cleanly before running facial emotion analysis.

## Prerequisites
- **Python 3.8+**
- **Required Packages:**
  ```bash
  pip install deepface opencv-python matplotlib tf-keras
