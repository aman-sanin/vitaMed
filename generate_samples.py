import numpy as np
import cv2
import os

os.makedirs("sample_images", exist_ok=True)

# Generate Mock MRI
mri = np.zeros((256, 256, 3), dtype=np.uint8)
cv2.ellipse(mri, (128, 128), (80, 100), 0, 0, 360, (150, 150, 150), -1)
# Add some \"brain\" texture
noise = np.random.randint(0, 50, (256, 256, 3), dtype=np.uint8)
mri = cv2.add(mri, noise)
# Add some darker regions
cv2.ellipse(mri, (100, 120), (20, 30), 0, 0, 360, (50, 50, 50), -1)
cv2.ellipse(mri, (156, 120), (20, 30), 0, 0, 360, (50, 50, 50), -1)
cv2.imwrite("sample_images/mri_sample.png", mri)

# Generate Mock CT
ct = np.zeros((256, 256, 3), dtype=np.uint8)
# Different intensity, slightly different alignment to simulate CT mapping
cv2.ellipse(ct, (130, 125), (78, 98), 5, 0, 360, (200, 200, 200), -1)
noise2 = np.random.randint(0, 30, (256, 256, 3), dtype=np.uint8)
ct = cv2.add(ct, noise2)
# Add regions mapping to MRI structure but different contrast
cv2.ellipse(ct, (102, 118), (18, 28), 5, 0, 360, (30, 30, 30), -1)
cv2.ellipse(ct, (158, 118), (18, 28), 5, 0, 360, (30, 30, 30), -1)
# Add skull (bright white outline)
cv2.ellipse(ct, (130, 125), (82, 102), 5, 0, 360, (255, 255, 255), 3)

cv2.imwrite("sample_images/ct_sample.png", ct)
print("Saved simulated MRI and CT samples to sample_images/")
