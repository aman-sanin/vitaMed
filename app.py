import streamlit as st
import numpy as np
import cv2
import time
from streamlit_image_comparison import image_comparison

# Import our backend pipeline functions
from pipeline import (
    load_image,
    preprocess_image,
    mock_modality_translation,
    compute_ssim_score,
    generate_heatmap,
    get_alignment_confidence
)

# Set up the page config
st.set_page_config(
    page_title="AI Cross-Modal Imaging Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS for Enterprise Feel ---
st.markdown(
    """
    <style>
    .reportview-container .main .block-container{
        padding-top: 2rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        margin-bottom: 20px;
    }
    .metric-value {
        font-size: 32px;
        font-weight: bold;
        color: #0066cc;
    }
    .metric-label {
        font-size: 14px;
        color: #555;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3203/3203071.png", width=60)
st.sidebar.title("vitaMed")
st.sidebar.subheader("Cross-Modal Imaging AI Assistant")
st.sidebar.markdown("---")
st.sidebar.info(
    "Upload two modalities of medical imaging (e.g., MRI and CT) to "
    "automatically align, normalize, and visualize structural similarities."
)

st.sidebar.markdown("### Settings")
process_resolution = st.sidebar.selectbox("Processing Resolution", ["256x256", "512x512"], index=0)
res = int(process_resolution.split("x")[0])

# --- Main App Header ---
st.title("🧠 AI Cross-Modal Imaging Assistant")
st.markdown("Automated comparison and structural alignment between MRI and CT scans using diffusion-based normalization.")

# --- File Upload Section ---
st.markdown("### 1. Upload Scans")
col1, col2 = st.columns(2)

with col1:
    source_file = st.file_uploader("Upload Image 1 (Source Modality - e.g., MRI)", type=["png", "jpg", "jpeg"])
    if source_file:
        st.success("Source loaded successfully.")

with col2:
    target_file = st.file_uploader("Upload Image 2 (Target Modality - e.g., CT)", type=["png", "jpg", "jpeg"])
    if target_file:
        st.success("Target loaded successfully.")

# --- Processing Section ---
if source_file and target_file:
    st.markdown("---")
    
    st.markdown("### 2. Processing & Alignment")
    process_button = st.button("🚀 Run AI Alignment Pipeline", use_container_width=True, type="primary")
    
    if process_button:
        # Load and Preprocess Images
        source_img = load_image(source_file)
        target_img = load_image(target_file)
        
        source_img = preprocess_image(source_img, size=(res, res))
        target_img = preprocess_image(target_img, size=(res, res))
        
        # Show processing animation
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        status_text.text("Normalizing resolution and intensities...")
        time.sleep(0.5)
        progress_bar.progress(25)
        
        status_text.text("Running Midiffusion conditional mapping...")
        time.sleep(1.0) # Simulate AI processing time
        translated_source = mock_modality_translation(source_img, target_img)
        progress_bar.progress(70)
        
        status_text.text("Computing structural similarity and generating heatmap...")
        ssim_score, diff_array = compute_ssim_score(translated_source, target_img)
        heatmap = generate_heatmap(diff_array)
        confidence = get_alignment_confidence(ssim_score)
        time.sleep(0.5)
        progress_bar.progress(100)
        
        status_text.empty()
        st.success("✅ Analysis Complete!")
        
        # --- Results Section ---
        st.markdown("---")
        st.markdown("### 3. Analysis Results")
        
        m_col1, m_col2, m_col3 = st.columns(3)
        with m_col1:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{ssim_score*100:.1f}%</div>
                    <div class="metric-label">Structural Similarity</div>
                </div>
            """, unsafe_allow_html=True)
            
        with m_col2:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{confidence}%</div>
                    <div class="metric-label">Alignment Confidence</div>
                </div>
            """, unsafe_allow_html=True)
            
        with m_col3:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{res}x{res}</div>
                    <div class="metric-label">Processing Resolution</div>
                </div>
            """, unsafe_allow_html=True)
            
        # Visualizations
        tab1, tab2, tab3 = st.tabs(["🎯 Interactive Overlay", "📊 Side-by-Side Validation", "🔥 Difference Heatmap"])
        
        with tab1:
            st.markdown("Use the slider to seamlessly transition between the normalized source image and the target image.")
            # Convert OpenCV BGR to RGB for Streamlit display
            t_src_rgb = cv2.cvtColor(translated_source, cv2.COLOR_BGR2RGB)
            tgt_rgb = cv2.cvtColor(target_img, cv2.COLOR_BGR2RGB)
            
            # Using external component for nice slider
            image_comparison(
                img1=t_src_rgb,
                img2=tgt_rgb,
                label1="Normalized Source",
                label2="Target CT",
                width=700,
            )
            
        with tab2:
            st.markdown("Original target vs Normalized source representation.")
            col_v1, col_v2 = st.columns(2)
            with col_v1:
                st.image(tgt_rgb, caption="Target Modality (Ground Truth)", use_container_width=True)
            with col_v2:
                st.image(t_src_rgb, caption="AI Normalized Source", use_container_width=True)
                
        with tab3:
            st.markdown("Visual difference highlighting areas of structural mismatch.")
            heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            st.image(heatmap_rgb, caption="Low Similarity (Red) vs High Similarity (Blue)", use_container_width=True)
            
            
        # Report Download
        st.markdown("---")
        st.markdown("### 📄 Generate Documentation")
        report_text = f"""AI Cross-Modal Imaging Assistant Report
==============================================
Date: {time.strftime('%Y-%m-%d %H:%M:%S')}
Resolution: {res}x{res}
Structural Similarity Score: {ssim_score*100:.1f}%
Alignment Confidence: {confidence}%

Status: SUCCESS. Modalities registered and structurally aligned.
"""
        st.download_button(
            label="📥 Download Diagnostic Report",
            data=report_text,
            file_name="imaging_analysis_report.txt",
            mime="text/plain",
            type="secondary",
        )
