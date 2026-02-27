import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

def load_image(file_buffer):
    """Loads an image from a Streamlit UploadedFile buffer into a numpy array."""
    file_bytes = np.asarray(bytearray(file_buffer.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    return image

def preprocess_image(image, size=(256, 256)):
    """Resizes the image and normalizes it for processing."""
    if image is None:
        return None
    resized = cv2.resize(image, size)
    return resized

def mock_modality_translation(source_img, target_img):
    """
    Mocks the diffusion-based modality mapping.
    For the hackathon demo, we use histogram matching to make the source image 
    intensity stats match the target image, simulating structural translation.
    """
    # Convert to LAB space for histogram matching
    src_lab = cv2.cvtColor(source_img, cv2.COLOR_BGR2LAB)
    tgt_lab = cv2.cvtColor(target_img, cv2.COLOR_BGR2LAB)

    # Match the L (luminance) channel
    src_l, src_a, src_b = cv2.split(src_lab)
    tgt_l, tgt_a, tgt_b = cv2.split(tgt_lab)

    # A simple histogram matching approximation
    src_hist, bins = np.histogram(src_l.flatten(), 256, [0,256])
    tgt_hist, bins = np.histogram(tgt_l.flatten(), 256, [0,256])

    src_cdf = src_hist.cumsum()
    src_cdf_normalized = src_cdf * float(src_hist.max()) / src_cdf.max()

    tgt_cdf = tgt_hist.cumsum()
    tgt_cdf_normalized = tgt_cdf * float(tgt_hist.max()) / tgt_cdf.max()

    lookup_table = np.zeros(256)
    lookup_val = 0
    for src_pixel_val in range(256):
        while tgt_cdf[lookup_val] < src_cdf[src_pixel_val] and lookup_val < 255:
            lookup_val += 1
        lookup_table[src_pixel_val] = lookup_val

    matched_l = cv2.LUT(src_l, lookup_table.astype(np.uint8))

    # Merge back
    matched_lab = cv2.merge((matched_l, src_a, src_b))
    translated_img = cv2.cvtColor(matched_lab, cv2.COLOR_LAB2BGR)
    
    # Blend slightly to keep some structural integrity of the original
    result = cv2.addWeighted(translated_img, 0.8, source_img, 0.2, 0)
    return result

def compute_ssim_score(img1, img2):
    """Computes the Structural Similarity Index between two images."""
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    
    score, diff = ssim(gray1, gray2, full=True)
    return score, diff

def generate_heatmap(diff):
    """Generates a visibly appealing heatmap from the SSIM difference."""
    # The diff is in [-1, 1], so we map it to [0, 255]
    diff_normalized = ((diff + 1) / 2.0 * 255).astype("uint8")
    
    # Invert so differences (lower SSIM) are hotter
    diff_inverted = 255 - diff_normalized
    
    heatmap = cv2.applyColorMap(diff_inverted, cv2.COLORMAP_JET)
    return heatmap

def get_alignment_confidence(ssim_score):
    """Generates a mock alignment confidence score based on SSIM."""
    # Base confidence off SSIM. SSIM of 0.8 -> ~90% confidence
    confidence = min(max(ssim_score * 100 + 15, 0), 99.9)
    return round(confidence, 1)
