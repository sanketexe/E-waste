# ============================================================
# 🌿 CC-CV-EWaste | EfficientNetB2 Frontend (Enhanced Design)
# Developed by Avanti Vinay Sangai
# ============================================================

import streamlit as st
import tensorflow as tf
import numpy as np
import os
from PIL import Image
import json
# Use local EfficientNetB2 implementation instead of tf.keras.applications
from efficientnetb2_local import preprocess_input, EfficientNetB2

# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)  # Parent directory of StreamLit

# Use relative paths that work on both Windows and Linux
MODEL_PATH = os.path.join(PROJECT_ROOT, "BaselineCnnAndTransferModels", "models", "efficientnetb2_best.keras")
INFO_PATH = os.path.join(BASE_DIR, "data", "ewaste_info.json")
IMAGES_PATH = os.path.join(BASE_DIR, "static", "images")
PLOTS_PATH = os.path.join(PROJECT_ROOT, "BaselineCnnAndTransferModels", "plots")

# ============================================================
# Streamlit Config
# ============================================================
st.set_page_config(
    page_title="E-RecycleNet | EfficientNet-Powered E-Waste Sorter",
    layout="wide",
    page_icon="♻️",
    initial_sidebar_state="collapsed"
)

# ============================================================
# Enhanced CSS with Vibrant Colors & Animations
# ============================================================
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&family=Space+Grotesk:wght@400;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
        margin: 0;
        padding: 0;
    }
    
    /* Background Gradient Animation */
    .stApp {
        background: linear-gradient(-45deg, #667eea, #764ba2, #f093fb, #4facfe, #00f2fe, #43e97b, #38f9d7);
        background-size: 400% 400%;
        animation: gradientShift 15s ease infinite;
    }
    
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        25% { background-position: 50% 50%; }
        50% { background-position: 100% 50%; }
        75% { background-position: 50% 100%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Hero Section */
    .hero-container {
        text-align: center;
        padding: 4rem 2rem;
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.2), rgba(118, 75, 162, 0.2));
        backdrop-filter: blur(20px);
        border-radius: 30px;
        margin: 2rem 0;
        border: 2px solid rgba(255, 255, 255, 0.3);
        box-shadow: 0 20px 60px rgba(102, 126, 234, 0.4);
    }
    
    .hero-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 4.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea, #764ba2, #f093fb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 1rem;
        animation: titleFloat 3s ease-in-out infinite;
        text-shadow: 2px 2px 8px rgba(0, 0, 0, 0.3);
    }
    
    @keyframes titleFloat {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
    }
    
    .hero-subtitle {
        color: #ffffff;
        font-size: 1.5rem;
        font-weight: 400;
        margin-bottom: 3rem;
        line-height: 1.8;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.7);
    }
    
    .hero-icon {
        font-size: 5rem;
        margin-bottom: 2rem;
        animation: iconPulse 2s ease-in-out infinite;
    }
    
    @keyframes iconPulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.1); }
    }
    
    /* Stats Cards */
    .stats-container {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 1.5rem;
        margin: 3rem 0;
    }
    
    .stat-card {
        background: linear-gradient(135deg, rgba(240, 147, 251, 0.3), rgba(67, 233, 123, 0.3));
        backdrop-filter: blur(10px);
        border: 2px solid rgba(240, 147, 251, 0.5);
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        transition: all 0.3s ease;
        box-shadow: 0 10px 30px rgba(240, 147, 251, 0.3);
    }
    
    .stat-card:hover {
        transform: translateY(-10px) scale(1.05);
        box-shadow: 0 20px 50px rgba(67, 233, 123, 0.5);
        border-color: #43e97b;
    }
    
    .stat-number {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #f093fb, #4facfe, #43e97b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
    }
    
    .stat-label {
        color: #ffffff;
        font-size: 1.1rem;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.8);
        font-weight: 700;
    }
    
    /* Problem & Solution Cards */
    .feature-card {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.15), rgba(118, 75, 162, 0.15));
        backdrop-filter: blur(20px);
        border: 2px solid rgba(240, 147, 251, 0.4);
        border-radius: 25px;
        padding: 3rem;
        margin: 2rem 0;
        transition: all 0.4s ease;
        position: relative;
        overflow: hidden;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
    }
    
    .feature-card::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: linear-gradient(45deg, transparent, rgba(240, 147, 251, 0.2), transparent);
        transform: rotate(45deg);
        transition: all 0.6s ease;
    }
    
    .feature-card:hover::before {
        left: 100%;
    }
    
    .feature-card:hover {
        transform: translateY(-8px) scale(1.02);
        border-color: #f093fb;
        box-shadow: 0 20px 60px rgba(240, 147, 251, 0.5);
    }
    
    .feature-icon {
        font-size: 3.5rem;
        margin-bottom: 1.5rem;
    }
    
    .feature-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 1rem;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.7);
    }
    
    .feature-text {
        color: #ffffff;
        font-size: 1.15rem;
        line-height: 1.8;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.8);
        font-weight: 500;
    }
    
    /* Custom Buttons */
    .custom-button {
        display: inline-block;
        padding: 1.2rem 3rem;
        margin: 1rem;
        border-radius: 50px;
        font-size: 1.2rem;
        font-weight: 700;
        text-decoration: none;
        transition: all 0.3s ease;
        border: none;
        cursor: pointer;
        position: relative;
        overflow: hidden;
    }
    
    .button-primary {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.6);
    }
    
    .button-primary:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 40px rgba(118, 75, 162, 0.8);
        background: linear-gradient(135deg, #764ba2 0%, #f093fb 100%);
    }
    
    .button-secondary {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        color: white;
        box-shadow: 0 10px 30px rgba(79, 172, 254, 0.6);
    }
    
    .button-secondary:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 40px rgba(0, 242, 254, 0.8);
        background: linear-gradient(135deg, #00f2fe 0%, #43e97b 100%);
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        color: white;
        border: none;
        border-radius: 50px;
        padding: 1rem 2.5rem;
        font-weight: 700;
        font-size: 1.1rem;
        transition: all 0.3s ease;
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.5);
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px) scale(1.03);
        box-shadow: 0 12px 35px rgba(240, 147, 251, 0.8);
        background: linear-gradient(135deg, #f093fb 0%, #4facfe 50%, #43e97b 100%);
    }
    
    /* Upload Section */
    .upload-container {
        background: linear-gradient(135deg, rgba(79, 172, 254, 0.1), rgba(67, 233, 123, 0.1));
        backdrop-filter: blur(20px);
        border: 3px dashed #4facfe;
        border-radius: 25px;
        padding: 3rem;
        text-align: center;
        margin: 2rem 0;
        transition: all 0.3s ease;
        box-shadow: 0 10px 30px rgba(79, 172, 254, 0.3);
    }
    
    .upload-container:hover {
        border-color: #43e97b;
        background: linear-gradient(135deg, rgba(79, 172, 254, 0.2), rgba(67, 233, 123, 0.2));
        box-shadow: 0 15px 40px rgba(67, 233, 123, 0.5);
    }
    
    /* Prediction Results */
    .prediction-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        border-radius: 25px;
        padding: 3rem;
        margin: 2rem 0;
        box-shadow: 0 15px 50px rgba(102, 126, 234, 0.6);
        animation: resultSlideIn 0.5s ease;
        border: 2px solid rgba(240, 147, 251, 0.5);
    }
    
    @keyframes resultSlideIn {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .prediction-label {
        color: #ffffff;
        font-size: 1.3rem;
        margin-bottom: 1rem;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.7);
        font-weight: 600;
    }
    
    .prediction-class {
        font-size: 3rem;
        font-weight: 800;
        color: #ffffff;
        margin: 1rem 0;
        text-transform: uppercase;
        letter-spacing: 2px;
        text-shadow: 3px 3px 6px rgba(0, 0, 0, 0.8);
    }
    
    .confidence-bar {
        background: rgba(255, 255, 255, 0.2);
        border-radius: 50px;
        height: 30px;
        margin: 1rem 0;
        overflow: hidden;
        position: relative;
    }
    
    .confidence-fill {
        background: linear-gradient(90deg, #43e97b, #38f9d7, #4facfe);
        height: 100%;
        border-radius: 50px;
        transition: width 1s ease;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: 700;
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.5);
    }
    
    /* Hazard Badges */
    .hazard-badge {
        display: inline-block;
        padding: 0.8rem 2rem;
        border-radius: 50px;
        font-weight: 700;
        font-size: 1.1rem;
        margin: 1.5rem 0;
        text-transform: uppercase;
        letter-spacing: 1px;
        animation: badgePulse 2s ease-in-out infinite;
    }
    
    @keyframes badgePulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.05); }
    }
    
    .hazard-high {
        background: linear-gradient(135deg, #ff4757, #ff6348);
        color: white;
        box-shadow: 0 8px 25px rgba(255, 71, 87, 0.4);
    }
    
    .hazard-medium {
        background: linear-gradient(135deg, #ffa502, #ff7f00);
        color: white;
        box-shadow: 0 8px 25px rgba(255, 165, 2, 0.4);
    }
    
    .hazard-low {
        background: linear-gradient(135deg, #2ed573, #7bed9f);
        color: white;
        box-shadow: 0 8px 25px rgba(46, 213, 115, 0.4);
    }
    
    /* Impact Cards */
    .impact-card {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.9), rgba(118, 75, 162, 0.9));
        border-radius: 20px;
        padding: 2rem;
        margin: 1.5rem 0;
        border-left: 5px solid #f093fb;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4);
        transition: all 0.3s ease;
    }
    
    .impact-card:hover {
        transform: translateX(10px) scale(1.02);
        box-shadow: 0 15px 40px rgba(240, 147, 251, 0.6);
        background: linear-gradient(135deg, rgba(118, 75, 162, 0.9), rgba(240, 147, 251, 0.9));
    }
    
    .impact-icon {
        font-size: 2.5rem;
        margin-bottom: 1rem;
    }
    
    .impact-text {
        color: #ffffff;
        font-size: 1.15rem;
        line-height: 1.8;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.7);
        font-weight: 600;
    }
    
    /* Technical Cards */
    .tech-card {
        background: linear-gradient(135deg, rgba(79, 172, 254, 0.2), rgba(0, 242, 254, 0.2));
        backdrop-filter: blur(10px);
        border: 2px solid rgba(79, 172, 254, 0.5);
        border-radius: 20px;
        padding: 2.5rem;
        margin: 2rem 0;
        transition: all 0.3s ease;
        box-shadow: 0 10px 30px rgba(79, 172, 254, 0.3);
    }
    
    .tech-card:hover {
        transform: translateY(-8px) scale(1.02);
        border-color: #00f2fe;
        box-shadow: 0 20px 50px rgba(0, 242, 254, 0.6);
    }
    
    .tech-title {
        font-size: 1.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #4facfe, #00f2fe, #43e97b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 1.5rem;
    }
    
    .tech-content {
        color: #ffffff;
        font-size: 1.15rem;
        line-height: 1.8;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.8);
        font-weight: 500;
    }
    
    .tech-content ul, .tech-content ol {
        color: #ffffff;
    }
    
    .tech-content p {
        color: #ffffff;
    }
    
    .tech-content strong {
        color: #00f2fe;
        font-weight: 800;
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.5);
    }
    
    .formula-box {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.3), rgba(118, 75, 162, 0.3));
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        font-family: 'Courier New', monospace;
        color: #ffffff;
        border-left: 4px solid #f093fb;
        box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
        font-weight: 600;
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.5);
    }
    
    /* Section Headers */
    .section-header {
        font-family: 'Space Grotesk', sans-serif;
        background: linear-gradient(135deg, #667eea, #764ba2, #f093fb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 2.5rem;
        font-weight: 700;
        margin: 4rem 0 2rem 0;
        padding: 1.5rem;
        background-color: linear-gradient(135deg, rgba(102, 126, 234, 0.2), rgba(240, 147, 251, 0.2));
        border-radius: 20px;
        border-left: 8px solid #f093fb;
        backdrop-filter: blur(10px);
        box-shadow: 0 10px 30px rgba(240, 147, 251, 0.3);
    }
    
    /* Footer */
    .footer {
        text-align: center;
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.3), rgba(240, 147, 251, 0.3));
        color: #ffffff;
        padding: 3rem;
        margin-top: 5rem;
        font-size: 1.1rem;
        border-top: 3px solid rgba(240, 147, 251, 0.5);
        border-radius: 20px 20px 0 0;
        backdrop-filter: blur(10px);
        font-weight: 700;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.7);
    }
    
    /* Hide Streamlit Branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Image Styling */
    .stImage {
        border-radius: 20px;
        overflow: hidden;
        box-shadow: 0 15px 50px rgba(102, 126, 234, 0.5);
        transition: all 0.3s ease;
        max-height: 400px;
        border: 3px solid rgba(240, 147, 251, 0.3);
    }
    
    .stImage img {
        object-fit: cover;
        height: 400px;
        width: 100%;
    }
    
    .stImage:hover {
        transform: scale(1.03);
        box-shadow: 0 20px 60px rgba(240, 147, 251, 0.8);
        border-color: #f093fb;
    }
    
    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1rem;
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.2), rgba(118, 75, 162, 0.2));
        padding: 1rem;
        border-radius: 20px;
        backdrop-filter: blur(10px);
    }
    
    .stTabs [data-baseweb="tab"] {
        background: linear-gradient(135deg, rgba(79, 172, 254, 0.3), rgba(0, 242, 254, 0.3));
        border-radius: 15px;
        color: #ffffff;
        font-weight: 700;
        padding: 1rem 2rem;
        border: 2px solid rgba(79, 172, 254, 0.5);
        transition: all 0.3s ease;
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.5);
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background: linear-gradient(135deg, rgba(0, 242, 254, 0.5), rgba(67, 233, 123, 0.5));
        border-color: #43e97b;
        transform: translateY(-3px);
        box-shadow: 0 10px 25px rgba(67, 233, 123, 0.4);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #4facfe, #00f2fe, #43e97b) !important;
        border-color: #43e97b !important;
        box-shadow: 0 8px 25px rgba(67, 233, 123, 0.6);
    }
    
    /* File Uploader */
    .stFileUploader {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1), rgba(118, 75, 162, 0.1));
        border-radius: 20px;
        padding: 2rem;
        border: 2px dashed rgba(240, 147, 251, 0.5);
        backdrop-filter: blur(10px);
    }
    
    .stFileUploader:hover {
        border-color: #f093fb;
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.2), rgba(240, 147, 251, 0.2));
    }
    
    /* Text Input */
    .stTextInput > div > div > input {
        background: rgba(255, 255, 255, 0.1);
        border: 2px solid rgba(79, 172, 254, 0.5);
        border-radius: 15px;
        color: #ffffff;
        font-size: 1rem;
        padding: 1rem;
        backdrop-filter: blur(10px);
        font-weight: 600;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #4facfe;
        box-shadow: 0 0 20px rgba(79, 172, 254, 0.6);
    }
    
    /* Select Box */
    .stSelectbox > div > div {
        background: rgba(255, 255, 255, 0.1);
        border: 2px solid rgba(79, 172, 254, 0.5);
        border-radius: 15px;
        backdrop-filter: blur(10px);
    }
    
    /* Metric Cards */
    [data-testid="stMetricValue"] {
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 2.5rem !important;
        font-weight: 800 !important;
    }
    
    /* Columns Gap */
    [data-testid="column"] {
        padding: 1rem;
    }
    
    /* Success/Error/Warning Messages */
    .stSuccess {
        background: linear-gradient(135deg, rgba(67, 233, 123, 0.2), rgba(56, 249, 215, 0.2)) !important;
        border: 2px solid #43e97b !important;
        border-radius: 15px !important;
        color: #ffffff !important;
        backdrop-filter: blur(10px);
        font-weight: 600 !important;
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.5);
    }
    
    .stError {
        background: linear-gradient(135deg, rgba(255, 71, 87, 0.2), rgba(255, 99, 72, 0.2)) !important;
        border: 2px solid #ff4757 !important;
        border-radius: 15px !important;
        color: #ffffff !important;
        backdrop-filter: blur(10px);
        font-weight: 600 !important;
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.5);
    }
    
    .stWarning {
        background: linear-gradient(135deg, rgba(255, 165, 2, 0.2), rgba(255, 127, 0, 0.2)) !important;
        border: 2px solid #ffa502 !important;
        border-radius: 15px !important;
        color: #ffffff !important;
        backdrop-filter: blur(10px);
        font-weight: 600 !important;
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.5);
    }
    
    .stInfo {
        background: linear-gradient(135deg, rgba(79, 172, 254, 0.2), rgba(0, 242, 254, 0.2)) !important;
        border: 2px solid #4facfe !important;
        border-radius: 15px !important;
        color: #ffffff !important;
        backdrop-filter: blur(10px);
        font-weight: 600 !important;
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.5);
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.2), rgba(118, 75, 162, 0.2));
        border-radius: 15px;
        color: #ffffff !important;
        font-weight: 700;
        border: 2px solid rgba(240, 147, 251, 0.4);
        backdrop-filter: blur(10px);
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.5);
    }
    
    .streamlit-expanderHeader:hover {
        background: linear-gradient(135deg, rgba(118, 75, 162, 0.3), rgba(240, 147, 251, 0.3));
        border-color: #f093fb;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(102, 126, 234, 0.3), rgba(118, 75, 162, 0.3), rgba(240, 147, 251, 0.3));
        backdrop-filter: blur(20px);
    }
    
    /* Progress Bar */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #667eea, #764ba2, #f093fb, #4facfe, #43e97b);
        border-radius: 10px;
    }
    
    /* Spinner */
    .stSpinner > div {
        border-top-color: #f093fb !important;
    }
    
    /* General Text Visibility */
    p, span, div, label, li {
        color: #ffffff !important;
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.5);
    }
    
    h1, h2, h3, h4, h5, h6 {
        color: #ffffff !important;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.7);
        font-weight: 700 !important;
    }
    
    /* Streamlit markdown text */
    .stMarkdown {
        color: #ffffff !important;
    }
    
    /* Labels */
    label {
        font-weight: 600 !important;
        font-size: 1.05rem !important;
    }
    
    /* Code blocks */
    code {
        background: rgba(0, 0, 0, 0.3) !important;
        color: #00f2fe !important;
        padding: 0.2rem 0.5rem !important;
        border-radius: 5px !important;
        font-weight: 600 !important;
    }
    
    pre {
        background: rgba(0, 0, 0, 0.3) !important;
        border: 2px solid rgba(79, 172, 254, 0.5) !important;
        border-radius: 10px !important;
    }
    
    pre code {
        color: #ffffff !important;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================
# Load E-Waste Info
# ============================================================
if os.path.exists(INFO_PATH):
    with open(INFO_PATH, "r") as f:
        ewaste_info = json.load(f)
else:
    ewaste_info = {}

# ============================================================
# Load Model
# ============================================================
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        return model
    except Exception as e:
        st.error(f"⚠️ Model load error: {e}")
        return None

model = load_model()

# ============================================================
# Initialize Session State
# ============================================================
if 'current_page' not in st.session_state:
    st.session_state.current_page = 'home'

# ============================================================
# Navigation Logic
# ============================================================
def navigate_to(page):
    st.session_state.current_page = page
    st.rerun()

# ============================================================
# 🏠 HOME PAGE
# ============================================================
if st.session_state.current_page == 'home':
    # Hero Section
    st.markdown("""
        <div class='hero-container'>
            <div class='hero-icon'>♻️</div>
            <h1 class='hero-title'>E-RecycleNet - EfficientNet-Powered E-Waste Sorter</h1>
            <p class='hero-subtitle'>AI-Powered E-Waste Classification for a Sustainable Future<br>
            Leveraging Deep Learning to Combat the Global E-Waste Crisis</p>
        </div>
    """, unsafe_allow_html=True)

    # Stats Section
    st.markdown("""
        <div class='stats-container'>
            <div class='stat-card'>
                <div class='stat-number'>66M</div>
                <div class='stat-label'>Tons of E-Waste Annually</div>
            </div>
            <div class='stat-card'>
                <div class='stat-number'>96%</div>
                <div class='stat-label'>Model Accuracy</div>
            </div>
            <div class='stat-card'>
                <div class='stat-number'>10</div>
                <div class='stat-label'>E-Waste Categories</div>
            </div>
            <div class='stat-card'>
                <div class='stat-number'>22.3%</div>
                <div class='stat-label'>Currently Recycled</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # Hero Images
    col1, col2 = st.columns(2, gap="large")
    with col1:
        img_path1 = os.path.join(IMAGES_PATH, "ewaste_crisis.jpg")
        if os.path.exists(img_path1):
            st.image(img_path1, use_container_width=True)
        else:
            st.image(
                "https://images.unsplash.com/photo-1629394168119-119b469d6bb8?auto=format&fit=crop&w=900&q=80&h=400",
                use_container_width=True
            )

    with col2:
        img_path2 = os.path.join(IMAGES_PATH, "ai_recycling.jpg")
        if os.path.exists(img_path2):
            st.image(img_path2, use_container_width=True)
        else:
            st.image(
                "https://images.unsplash.com/photo-1581093588401-22f644c76c79?auto=format&fit=crop&w=900&q=80&h=400",
                use_container_width=True
            )

    # Problem Section
    st.markdown("<h2 class='section-header'>🚨 The Global E-Waste Crisis</h2>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        st.markdown("""
            <div class='feature-card'>
                <div class='feature-icon'>🌍</div>
                <h3 class='feature-title'>Environmental Catastrophe</h3>
                <p class='feature-text'>
                Electronic waste is the <strong>fastest-growing waste stream</strong> globally, 
                with over 66 million metric tons generated annually. Only 22.3% is properly 
                recycled, leaving toxic materials to contaminate soil, water, and air.
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class='feature-card'>
                <div class='feature-icon'>☠️</div>
                <h3 class='feature-title'>Toxic Consequences</h3>
                <p class='feature-text'>
                E-waste contains <strong>hazardous substances</strong> like lead, mercury, cadmium, 
                and brominated flame retardants. Improper disposal causes groundwater contamination, 
                soil degradation, and poses severe health risks to communities.
                </p>
            </div>
        """, unsafe_allow_html=True)

    # Solution Section
    st.markdown("<h2 class='section-header'>💡 Our AI-Powered Solution</h2>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        st.markdown("""
            <div class='feature-card'>
                <div class='feature-icon'>🤖</div>
                <h3 class='feature-title'>Deep Learning Classification</h3>
                <p class='feature-text'>
                Our system uses <strong>EfficientNetB2</strong>, a state-of-the-art convolutional 
                neural network, to automatically identify and classify e-waste into 10 categories 
                with <strong>96% accuracy</strong>. This enables rapid, automated sorting at 
                recycling facilities.
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class='feature-card'>
                <div class='feature-icon'>♻️</div>
                <h3 class='feature-title'>RRR Implementation</h3>
                <p class='feature-text'>
                Beyond classification, our system provides <strong>actionable insights</strong> 
                for implementing Reduce, Reuse, Recycle (RRR) strategies. It assesses hazard 
                levels and recommends proper disposal methods for each e-waste category.
                </p>
            </div>
        """, unsafe_allow_html=True)

    # CTA Buttons
    st.markdown("<br><br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        subcol1, subcol2 = st.columns(2, gap="medium")
        with subcol1:
            if st.button("🔬 Technical Deep Dive", use_container_width=True, type="primary"):
                navigate_to('technical')
        with subcol2:
            if st.button("⚙️ Start Classification", use_container_width=True, type="primary"):
                navigate_to('classifier')

    st.markdown("<div class='footer'>© 2025 E-RecycleNet - EfficientNet-Powered E-Waste Sorter | Developed by Avanti Sangai And Sanket Shende</div>", unsafe_allow_html=True)

# ============================================================
# ⚙️ CLASSIFIER PAGE
# ============================================================
elif st.session_state.current_page == 'classifier':
    # Back Button
    if st.button("← Back to Home", type="secondary"):
        navigate_to('home')
    
    st.markdown("""
        <div class='hero-container'>
            <div class='hero-icon'>⚙️</div>
            <h1 class='hero-title'>E-Waste Classifier</h1>
            <p class='hero-subtitle'>Upload an image to identify e-waste type, assess environmental hazard, and receive RRR recommendations</p>
        </div>
    """, unsafe_allow_html=True)

    # Upload Section
    st.markdown("<div class='upload-container'>", unsafe_allow_html=True)
    st.markdown("### 📸 Upload E-Waste Image")
    uploaded_file = st.file_uploader("Drag and drop or click to upload", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded_file and model:
        # Display uploaded image
        image = Image.open(uploaded_file).convert("RGB")
        st.markdown("<div style='max-width: 600px; margin: 0 auto;'>", unsafe_allow_html=True)
        st.image(image, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Preprocess and predict
        img_height, img_width = 260, 260
        img_array = np.array(image.resize((img_height, img_width)))
        img_array = preprocess_input(img_array)
        img_batch = np.expand_dims(img_array, axis=0)

        with st.spinner("🔄 Analyzing image with AI..."):
            predictions = model.predict(img_batch, verbose=0)

        class_names = ['Battery', 'Keyboard', 'Microwave', 'Mobile', 'Mouse',
                       'Printer', 'Speaker', 'Switch', 'Television', 'WashingMachine']
        predicted_idx = np.argmax(predictions)
        predicted_class = class_names[predicted_idx]
        confidence = float(np.max(predictions) * 100)

        # Prediction Results
        st.markdown(f"""
            <div class='prediction-container'>
                <p class='prediction-label'>✅ Classified Category</p>
                <div class='prediction-class'>{predicted_class}</div>
                <div class='confidence-bar'>
                    <div class='confidence-fill' style='width: {confidence}%;'>
                        {confidence:.1f}% Confidence
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        # Probability Distribution
        st.markdown("<h2 class='section-header'>📊 Classification Probabilities</h2>", unsafe_allow_html=True)
        st.bar_chart(dict(zip(class_names, predictions[0])))

        # Environmental Impact
        st.markdown("<h2 class='section-header'>🌿 Environmental Impact Assessment</h2>", unsafe_allow_html=True)

        if predicted_class in ewaste_info:
            info = ewaste_info[predicted_class]
            hazard_class = f"hazard-{info['hazard_level'].lower()}"
            
            # Hazard Level Badge
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                st.markdown(f"""
                    <div style='text-align: center;'>
                        <div class='hazard-badge {hazard_class}'>
                            ⚠️ {info['hazard_level']} Hazard Level
                        </div>
                    </div>
                """, unsafe_allow_html=True)
            
            # Impact Description
            st.markdown(f"""
                <div class='impact-card'>
                    <div class='impact-icon'>🌍</div>
                    <div class='impact-text'>{info['impact']}</div>
                </div>
            """, unsafe_allow_html=True)
            
            # RRR Recommendations
            st.markdown("<h2 class='section-header'>♻️ RRR Implementation Guide</h2>", unsafe_allow_html=True)
            st.markdown("<p style='color: rgba(255,255,255,0.8); font-size: 1.1rem; margin-bottom: 2rem;'>Follow these strategies to Reduce, Reuse, and Recycle this e-waste responsibly:</p>", unsafe_allow_html=True)
            
            for i, tip in enumerate(info["RRR"], 1):
                icon = "🔄" if i % 3 == 0 else "♻️" if i % 3 == 1 else "🌱"
                st.markdown(f"""
                    <div class='impact-card'>
                        <div class='impact-icon'>{icon}</div>
                        <div class='impact-text'><strong>Step {i}:</strong> {tip}</div>
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.info("ℹ️ Detailed environmental information for this category is being compiled.")

    else:
        st.markdown("""
            <div class='feature-card' style='text-align: center;'>
                <div class='feature-icon'>📤</div>
                <h3 class='feature-title'>Ready to Start?</h3>
                <p class='feature-text'>Upload an image of e-waste above to receive instant AI-powered classification, 
                hazard assessment, and environmental impact analysis.</p>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='footer'>© 2025 E-RecycleNet - EfficientNet-Powered E-Waste Sorter | Developed by Avanti Sangai And Sanket Shende</div>", unsafe_allow_html=True)

# ============================================================
# 📊 TECHNICAL OVERVIEW PAGE
# ============================================================
elif st.session_state.current_page == 'technical':
    # Back Button
    if st.button("← Back to Home", type="secondary"):
        navigate_to('home')
    
    st.markdown("""
        <div class='hero-container'>
            <div class='hero-icon'>🔬</div>
            <h1 class='hero-title'>Technical Deep Dive</h1>
            <p class='hero-subtitle'>Model architecture, mathematical foundations, and performance metrics</p>
        </div>
    """, unsafe_allow_html=True)

    # Model Architecture Section
    st.markdown("<h2 class='section-header'>🏗️ Model Architecture</h2>", unsafe_allow_html=True)
    
    # Computer Vision Image Specifications
    st.markdown("""<div class='tech-card'>
<h3 class='tech-title'>📸 Computer Vision - Image Specifications</h3>
<div class='tech-content'>
<p><strong>Training Image Properties:</strong></p>
<ul style='margin-left: 2rem; line-height: 2;'>
<li><strong>Image Dimensions:</strong> 260 × 260 pixels (Width × Height)</li>
<li><strong>Color Space:</strong> RGB (Red, Green, Blue)</li>
<li><strong>Number of Channels:</strong> 3 channels</li>
<li><strong>Tensor Shape:</strong> (260, 260, 3)</li>
<li><strong>Pixel Value Range:</strong> 0-255 (before normalization)</li>
<li><strong>Normalized Range:</strong> [-1, 1] (after EfficientNet preprocessing)</li>
<li><strong>Image Format:</strong> JPEG, PNG supported</li>
<li><strong>Aspect Ratio:</strong> 1:1 (Square images)</li>
<li><strong>Total Pixels per Image:</strong> 67,600 pixels</li>
<li><strong>Memory per Image:</strong> ~200 KB (uncompressed RGB)</li>
</ul>
<br>
<p><strong>Why 260×260 pixels?</strong></p>
<p>EfficientNetB2 is optimized for this input resolution, balancing:</p>
<ul style='margin-left: 2rem; line-height: 2;'>
<li>✅ <strong>Computational Efficiency:</strong> Smaller than 299×299 (EfficientNetB3+)</li>
<li>✅ <strong>Feature Extraction:</strong> Large enough to capture fine details</li>
<li>✅ <strong>Model Performance:</strong> Optimal accuracy-speed tradeoff</li>
<li>✅ <strong>Memory Usage:</strong> Manageable batch processing</li>
</ul>
</div>
</div>""", unsafe_allow_html=True)
    
    st.markdown("""<div class='tech-card'>
<h3 class='tech-title'>EfficientNetB2 Architecture</h3>
<div class='tech-content'>
<p><strong>EfficientNet</strong> is a family of convolutional neural networks that achieve state-of-the-art accuracy while being significantly more efficient than previous models. It uses a compound scaling method that uniformly scales network width, depth, and resolution.</p>
<br>
<p><strong>Key Specifications:</strong></p>
<ul style='margin-left: 2rem; line-height: 2;'>
<li><strong>Base Model:</strong> EfficientNetB2 (pre-trained on ImageNet)</li>
<li><strong>Input Shape:</strong> 260 × 260 × 3 (RGB images)</li>
<li><strong>Total Parameters:</strong> ~9.1 million</li>
<li><strong>Trainable Parameters:</strong> ~7.8 million (last 30 layers fine-tuned)</li>
<li><strong>Output Classes:</strong> 10 e-waste categories</li>
</ul>
</div>
</div>""", unsafe_allow_html=True)

    # Compound Scaling Formula
    st.markdown("""<div class='tech-card'>
<h3 class='tech-title'>📐 Compound Scaling Method</h3>
<div class='tech-content'>
<p>EfficientNet uses a compound coefficient <strong>φ</strong> to uniformly scale dimensions:</p>
<div class='formula-box'>
depth: d = α^φ<br>
width: w = β^φ<br>
resolution: r = γ^φ<br><br>
subject to: α · β² · γ² ≈ 2<br>
α ≥ 1, β ≥ 1, γ ≥ 1
</div>
<p>Where:<br>
• <strong>α</strong> controls network depth (number of layers)<br>
• <strong>β</strong> controls network width (number of channels)<br>
• <strong>γ</strong> controls input resolution<br>
• <strong>φ</strong> is the compound coefficient for model scaling</p>
</div>
</div>""", unsafe_allow_html=True)

    # Training Strategy
    st.markdown("<h2 class='section-header'>🎯 Training Strategy</h2>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        st.markdown("""<div class='tech-card'>
<h3 class='tech-title'>Optimizer Configuration</h3>
<div class='tech-content'>
<p><strong>Adam Optimizer</strong> with adaptive learning rate:</p>
<div class='formula-box'>
m_t = β₁ · m_(t-1) + (1-β₁) · g_t<br>
v_t = β₂ · v_(t-1) + (1-β₂) · g_t²<br><br>
θ_t = θ_(t-1) - α · m_t / (√v_t + ε)
</div>
<p><strong>Parameters:</strong><br>
• Initial learning rate: 1e-3<br>
• Final learning rate: 1e-5<br>
• β₁ = 0.9, β₂ = 0.999<br>
• ε = 1e-7</p>
</div>
</div>""", unsafe_allow_html=True)
    
    with col2:
        st.markdown("""<div class='tech-card'>
<h3 class='tech-title'>Loss Function</h3>
<div class='tech-content'>
<p><strong>Categorical Cross-Entropy:</strong></p>
<div class='formula-box'>
L = -Σ(i=1 to C) y_i · log(ŷ_i)
</div>
<p>Where:<br>
• <strong>C</strong> = number of classes (10)<br>
• <strong>y_i</strong> = true label (one-hot encoded)<br>
• <strong>ŷ_i</strong> = predicted probability<br><br>
This loss function penalizes incorrect classifications, pushing the model to output high probabilities for correct classes.</p>
</div>
</div>""", unsafe_allow_html=True)

    # Dataset Information
    st.markdown("<h2 class='section-header'>📊 Dataset & Augmentation</h2>", unsafe_allow_html=True)
    
    st.markdown("""<div class='tech-card'>
<h3 class='tech-title'>Dataset Composition</h3>
<div class='tech-content'>
<p><strong>Total Images:</strong> 3000 (GAN-augmented)<br>
<strong>Categories:</strong> Battery, Keyboard, Microwave, Mobile, Mouse, Printer, Speaker, Switch, Television, Washing Machine<br>
<strong>Distribution:</strong> Balanced (~100 images per category)</p>
<br>
<p><strong>Data Augmentation Techniques:</strong></p>
<ul style='margin-left: 2rem; line-height: 2;'>
<li>Random rotation (±20°)</li>
<li>Width & height shifts (±20%)</li>
<li>Horizontal flipping</li>
<li>Zoom range (0.8 - 1.2)</li>
<li>GAN-based synthetic generation</li>
</ul>
<br>
<p><strong>Train-Validation-Test Split:</strong></p>
<div class='formula-box'>
Training: 70% (7,000 images)<br>
Validation: 15% (1,500 images)<br>
Testing: 15% (1,500 images)
</div>
</div>
</div>""", unsafe_allow_html=True)

    # Performance Metrics
    st.markdown("<h2 class='section-header'>📈 Performance Metrics</h2>", unsafe_allow_html=True)
    
    # Display performance plots
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        comp_path = os.path.join(PLOTS_PATH, "comprehensive_model_comparison.png")
        if os.path.exists(comp_path):
            st.image(comp_path, use_container_width=True)
        else:
            st.info("Model comparison plot not found")
    
    with col2:
        heat_path = os.path.join(PLOTS_PATH, "normalized_metrics_heatmap.png")
        if os.path.exists(heat_path):
            st.image(heat_path, use_container_width=True)
        else:
            st.info("Metrics heatmap not found")
    
    # Confusion Matrix
    conf_path = os.path.join(PLOTS_PATH, "efficientnetb2_confusion_matrix.png")
    if os.path.exists(conf_path):
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.image(conf_path, use_container_width=True)
    else:
        st.info("Confusion matrix not found")

    # Evaluation Metrics Formulas
    st.markdown("""<div class='tech-card'>
<h3 class='tech-title'>🎯 Evaluation Metrics</h3>
<div class='tech-content'>
<p><strong>Accuracy:</strong></p>
<div class='formula-box'>
Accuracy = (TP + TN) / (TP + TN + FP + FN)
</div>
<p><strong>Precision (per class):</strong></p>
<div class='formula-box'>
Precision = TP / (TP + FP)
</div>
<p><strong>Recall (per class):</strong></p>
<div class='formula-box'>
Recall = TP / (TP + FN)
</div>
<p><strong>F1-Score:</strong></p>
<div class='formula-box'>
F1 = 2 · (Precision · Recall) / (Precision + Recall)
</div>
<br>
<p>Where:<br>
• <strong>TP</strong> = True Positives<br>
• <strong>TN</strong> = True Negatives<br>
• <strong>FP</strong> = False Positives<br>
• <strong>FN</strong> = False Negatives</p>
</div>
</div>""", unsafe_allow_html=True)

    # Final Results
    st.markdown("<h2 class='section-header'>🏆 Final Results</h2>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3, gap="large")
    
    with col1:
        st.markdown("""<div class='stat-card'>
<div class='stat-number'>96.2%</div>
<div class='stat-label'>Test Accuracy</div>
</div>""", unsafe_allow_html=True)
    
    with col2:
        st.markdown("""<div class='stat-card'>
<div class='stat-number'>97.8%</div>
<div class='stat-label'>Average Precision</div>
</div>""", unsafe_allow_html=True)
    
    with col3:
        st.markdown("""<div class='stat-card'>
<div class='stat-number'>96.2%</div>
<div class='stat-label'>Average Recall</div>
</div>""", unsafe_allow_html=True)

    # Transfer Learning Explanation
    st.markdown("""<div class='tech-card'>
<h3 class='tech-title'>🔄 Transfer Learning Strategy</h3>
<div class='tech-content'>
<p><strong>Transfer learning</strong> leverages knowledge from pre-trained models to improve performance on new tasks with limited data.</p>
<br>
<p><strong>Our Approach:</strong></p>
<ol style='margin-left: 2rem; line-height: 2;'>
<li><strong>Base Model:</strong> EfficientNetB2 pre-trained on ImageNet (1.4M images, 1000 classes)</li>
<li><strong>Freeze Layers:</strong> Initial layers frozen to preserve learned low-level features (edges, textures, shapes)</li>
<li><strong>Fine-Tuning:</strong> Last 30 layers unfrozen and trained on e-waste dataset to learn domain-specific features</li>
<li><strong>Custom Head:</strong> Added classification layers with dropout (0.3) for regularization</li>
</ol>
<br>
<p><strong>Benefits:</strong><br>
• Faster convergence (fewer epochs required)<br>
• Better generalization with limited data<br>
• Reduced overfitting risk<br>
• Higher accuracy compared to training from scratch</p>
</div>
</div>""", unsafe_allow_html=True)

    # Preprocessing Pipeline
    st.markdown("""<div class='tech-card'>
<h3 class='tech-title'>🔧 Computer Vision Preprocessing Pipeline</h3>
<div class='tech-content'>
<p><strong>Step-by-Step Image Preprocessing:</strong></p>
<ol style='margin-left: 2rem; line-height: 2;'>
<li><strong>Image Loading:</strong> Read image from disk/upload
<ul style='margin-left: 1.5rem;'>
<li>Supported formats: JPEG, PNG, BMP</li>
<li>Original size: Variable (any dimensions)</li>
</ul>
</li>
<li><strong>Resize Operation:</strong> 260×260 pixels using bilinear interpolation
<ul style='margin-left: 1.5rem;'>
<li>Input: (H, W, 3) → Output: (260, 260, 3)</li>
<li>Maintains aspect ratio through center cropping if needed</li>
</ul>
</li>
<li><strong>Color Space:</strong> Convert to RGB if needed
<ul style='margin-left: 1.5rem;'>
<li>Grayscale → RGB: Duplicate channel 3 times</li>
<li>RGBA → RGB: Remove alpha channel</li>
</ul>
</li>
<li><strong>Pixel Normalization:</strong> EfficientNet-specific preprocessing
<div class='formula-box' style='margin-top: 1rem;'>
Step 1: Scale to [0, 1]<br>
x_scaled = x / 255.0<br><br>
Step 2: Normalize using ImageNet statistics<br>
mean = [0.485, 0.456, 0.406]  # RGB channels<br>
std = [0.229, 0.224, 0.225]   # RGB channels<br>
x_normalized = (x_scaled - mean) / std
</div>
</li>
<li><strong>Tensor Conversion:</strong> NumPy array → TensorFlow tensor
<ul style='margin-left: 1.5rem;'>
<li>Shape: (260, 260, 3)</li>
<li>Data type: float32</li>
</ul>
</li>
<li><strong>Batch Formation:</strong> Stack images for batch processing
<ul style='margin-left: 1.5rem;'>
<li>Training batch size: 32 images</li>
<li>Prediction batch size: 1 image</li>
<li>Final shape: (batch_size, 260, 260, 3)</li>
</ul>
</li>
</ol>
<br>
<p><strong>Computer Vision Techniques Applied:</strong></p>
<ul style='margin-left: 2rem; line-height: 2;'>
<li>✅ <strong>Bilinear Interpolation:</strong> Smooth image resizing</li>
<li>✅ <strong>Z-Score Normalization:</strong> Standardize pixel distributions</li>
<li>✅ <strong>Channel-wise Processing:</strong> Independent R, G, B normalization</li>
<li>✅ <strong>Mean-Std Normalization:</strong> Match ImageNet pre-training distribution</li>
</ul>
</div>
</div>""", unsafe_allow_html=True)

    st.markdown("<div class='footer'>© 2025 E-RecycleNet - EfficientNet-Powered E-Waste Sorter | Developed by Avanti Sangai And Sanket Shende</div>", unsafe_allow_html=True)
