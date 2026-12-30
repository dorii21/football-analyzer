import sys
import cv2
import matplotlib
import numpy as np
import pandas as pd
import streamlit
import torch
import ultralytics

print("Python :", sys.version.split()[0])
print("OpenCV :", cv2.__version__)
print("NumPy :", np.__version__)
print("pandas :", pd.__version__)
print("Matplotlib :", matplotlib.__version__)
print("Streamlit :", streamlit.__version__)
print("Ultralytics :", ultralytics.__version__)
print("PyTorch :", torch.__version__)
print(
    "CUDA (GPU) :",
    torch.cuda.is_available(),
    torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
)
