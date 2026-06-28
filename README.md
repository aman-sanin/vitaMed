# vitaMed 🧠

**AI Cross-Modal Imaging Assistant** — Automated comparison and structural alignment between medical imaging modalities using diffusion-based normalization.

## Overview

vitaMed is an intelligent medical imaging application that enables seamless alignment and comparison of different imaging modalities (e.g., MRI and CT scans). Using advanced image processing techniques and AI-driven diffusion-based normalization, vitaMed automatically registers, aligns, and visualizes structural similarities between medical images from different sources.

### Key Features

- **📊 Cross-Modal Registration** — Automatically align images from different medical imaging modalities
- **🔄 Modality Translation** — Apply diffusion-based histogram matching to normalize image intensities across modalities
- **📈 Structural Similarity Analysis** — Compute SSIM (Structural Similarity Index) scores for quantitative alignment validation
- **🔥 Visual Heatmaps** — Generate intuitive difference heatmaps highlighting areas of structural mismatch
- **🎯 Interactive Visualization** — Seamless slider-based comparison between normalized and target images
- **📄 Report Generation** — Download diagnostic reports with alignment metrics and confidence scores
- **⚙️ Configurable Resolution** — Process images at 256x256 or 512x512 resolution based on your needs

## Project Structure

```
vitaMed/
├── app.py                  # Main Streamlit web application
├── pipeline.py             # Core image processing pipeline
├── generate_samples.py     # Utility to generate sample medical images
├── requirements.txt        # Python package dependencies
└── sample_images/          # Directory for test images
```

### File Descriptions

- **`app.py`** — Streamlit-based user interface for the AI imaging assistant. Handles file uploads, user interaction, and visualization of results.
- **`pipeline.py`** — Core image processing functions:
  - `load_image()` — Load images from file buffers
  - `preprocess_image()` — Resize and normalize images
  - `mock_modality_translation()` — Diffusion-based histogram matching
  - `compute_ssim_score()` — Calculate structural similarity
  - `generate_heatmap()` — Create visual difference maps
  - `get_alignment_confidence()` — Compute confidence metrics
- **`generate_samples.py`** — Generate synthetic sample medical images for testing and demonstration

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/aman-sanin/vitaMed.git
   cd vitaMed
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Running the Application

Start the Streamlit web application:

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

### Workflow

1. **Upload Scans**
   - Upload two medical imaging scans (PNG, JPG, or JPEG format)
   - Image 1: Source modality (e.g., MRI)
   - Image 2: Target modality (e.g., CT)

2. **Configure Settings**
   - Select processing resolution (256x256 or 512x512) from the sidebar
   - Adjust other parameters as needed

3. **Run AI Alignment**
   - Click the "🚀 Run AI Alignment Pipeline" button
   - Monitor real-time processing status with progress indicators

4. **Review Results**
   - **Structural Similarity Score** — Quantitative measure of image alignment (0-100%)
   - **Alignment Confidence** — Confidence metric derived from SSIM
   - **Processing Resolution** — Actual resolution used for analysis

5. **Visualize & Validate**
   - **Interactive Overlay** — Use slider to transition between normalized source and target
   - **Side-by-Side Validation** — Direct comparison of both images
   - **Difference Heatmap** — Visual indication of structural mismatches (red = low similarity, blue = high similarity)

6. **Download Report**
   - Export diagnostic report with timestamp, metrics, and status

## Dependencies

| Package | Purpose |
|---------|---------|
| `streamlit` | Web framework for interactive UI |
| `numpy` | Numerical computing |
| `opencv-python` | Image processing and manipulation |
| `streamlit-image-comparison` | Interactive image comparison slider |
| `scikit-image` | Image processing algorithms (SSIM) |

See `requirements.txt` for exact versions.

## Technical Details

### Image Processing Pipeline

1. **Image Loading** — Load images from user uploads into numpy arrays
2. **Preprocessing** — Resize images to selected resolution and normalize
3. **Modality Translation** — Apply histogram matching in LAB color space to align intensity distributions
4. **SSIM Computation** — Calculate structural similarity index between images
5. **Heatmap Generation** — Create visual difference maps using JET colormap
6. **Confidence Scoring** — Derive alignment confidence from SSIM metrics

### Algorithm: Diffusion-Based Histogram Matching

The core normalization uses histogram matching in LAB color space:
- Extract L (luminance) channel from both images
- Compute cumulative distribution functions (CDFs) for intensity histograms
- Build lookup table to map source intensities to target intensities
- Apply transformation and blend with original for structural integrity

## Future Enhancements

- [ ] Support for 3D volumetric medical data (DICOM format)
- [ ] Real diffusion model integration for modality translation
- [ ] Advanced registration algorithms (B-spline, non-rigid)
- [ ] Multi-modal image fusion
- [ ] Patient data management and history tracking
- [ ] Export results in standard medical formats
- [ ] Performance optimization for large-scale images
- [ ] Integration with medical imaging standards (DICOM, NIfTI)

## Contributing

Contributions are welcome! Please feel free to:
- Report bugs and issues
- Suggest new features
- Submit pull requests with improvements
- Improve documentation

## License

This project is currently unlicensed. Please see the repository for more details or contact the maintainer.

## Author

**Aman Sanin** — [@aman-sanin](https://github.com/aman-sanin)

## Disclaimer

**vitaMed is a research/demonstration project** and should **NOT** be used for clinical diagnosis or medical decision-making without proper validation and regulatory approval. Always consult qualified medical professionals for diagnostic purposes.

---

**Built with ❤️ for advancing medical imaging technology**
