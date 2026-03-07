import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from model.models import BFRegressionModel
from preprocess import preprocess_image

# Load trained PyTorch model
model = BFRegressionModel()
model.load_state_dict(torch.load("../model/checkpoints/bf_model_fake.pt", map_location='cpu'))
model.eval()


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_PATH = os.path.join(PROJECT_ROOT, "docs", "Final_Draft_of_AI_Image.png")

front = preprocess_image(IMG_PATH)
side = preprocess_image(IMG_PATH)

# Convert to PyTorch tensors
front_torch = torch.from_numpy(front).unsqueeze(0)
side_torch = torch.from_numpy(side).unsqueeze(0)

# Run inference
with torch.no_grad():
    bf_percent = model(front_torch, side_torch)
    print(f"Predicted body fat %: {bf_percent.item():.1f}%")
