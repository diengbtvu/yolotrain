"""
Configuration file for YOLO Training
"""

import os

# Dataset directory - Đường dẫn tới aligned faces dataset
DATASET_DIR = '/home/ngocgiau/Downloads/aligned_faces'

# Results directory - Nơi lưu model weights cuối cùng
RESULTS_DIR = os.path.join(os.getcwd(), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

# Random seed for reproducibility
RANDOM_SEED = 42

