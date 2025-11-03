# ============================================================
# 🌿 CC-CV-EWaste | EfficientNetB2 Frontend with MySQL
# Developed by Avanti Vinay Sangai
# ============================================================

import streamlit as st
import tensorflow as tf
import numpy as np
import os
from PIL import Image
import mysql.connector
from mysql.connector import Error
# Use local EfficientNetB2 implementation instead of tf.keras.applications
from efficientnetb2_local import preprocess_input, EfficientNetB2

# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)  # Parent directory of StreamLit

# Use relative paths that work on both Windows and Linux
MODEL_PATH = os.path.join(PROJECT_ROOT, "BaselineCnnAndTransferModels", "models", "efficientnetb2_best.keras")
IMAGES_PATH = os.path.join(BASE_DIR, "static", "images")
PLOTS_PATH = os.path.join(PROJECT_ROOT, "BaselineCnnAndTransferModels", "plots")

# ============================================================
# 🔐 MySQL Database Configuration
# ============================================================
DB_CONFIG = {
    "host": "127.0.0.1",
    "port": 3306,
    "database": "erecyclenet_db",
    "user": "root",
    "password": "avanti/12"
}

# ============================================================
# 🔌 MySQL Connection Functions
# ============================================================
@st.cache_resource
def create_db_connection():
    """Create a cached database connection"""
    try:
        connection = mysql.connector.connect(**DB_CONFIG)
        return connection
    except Error as e:
        st.error(f"❌ Database Connection Error: {e}")
        return None

def get_ewaste_info(waste_type):
    """Fetch RRR information from MySQL database"""
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        cursor = conn.cursor(dictionary=True)
        
        # Query to get waste info - handle case sensitivity
        query = "SELECT * FROM t_ewaste_info WHERE LOWER(Waste_Type) = LOWER(%s)"
        cursor.execute(query, (waste_type,))
        result = cursor.fetchone()
        
        cursor.close()
        conn.close()
        
        if result:
            # Map database columns to expected format
            return {
                "Waste_Type": result['Waste_Type'],
                "Reduce": result['Reduce'],
                "Reuse": result['Reuse'],
                "Recycle": result['Recycle'],
                "hazard_level": get_hazard_level(waste_type),
                "impact": get_environmental_impact(waste_type)
            }
        else:
            return None
            
    except Error as e:
        st.error(f"❌ Database Query Error: {e}")
        return None

def get_hazard_level(waste_type):
    """Determine hazard level based on waste type"""
    high_hazard = ['Battery', 'PCB', 'Microwave', 'Television']
    medium_hazard = ['Mobile', 'Printer', 'Washing Machine']
    
    if waste_type in high_hazard:
        return "High"
    elif waste_type in medium_hazard:
        return "Medium"
    else:
        return "Low"

def get_environmental_impact(waste_type):
    """Get environmental impact description"""
    impacts = {
        'Battery': 'Batteries contain toxic heavy metals like lead, mercury, and cadmium. Improper disposal can contaminate soil and groundwater, posing serious health risks.',
        'Keyboard': 'Keyboards contain plastic and small electronic components. While lower in toxicity, they contribute to landfill waste and take centuries to decompose.',
        'Microwave': 'Microwaves contain beryllium oxide in magnetrons and may have PCBs in older models. These materials are carcinogenic and require special handling.',
        'Mobile': 'Mobile phones contain precious metals and toxic substances including lead, mercury, and brominated flame retardants. Improper disposal leads to resource waste and pollution.',
        'Mouse': 'Computer mice contain plastics, small amounts of heavy metals, and electronic components. While less hazardous, they still contribute to e-waste accumulation.',
        'PCB': 'Printed Circuit Boards contain heavy metals (lead, mercury, cadmium) and hazardous flame retardants. These materials are highly toxic and can leach into soil and water.',
        'Printer': 'Printers contain plastics, metals, and potentially hazardous toner cartridges. Toner particles can be harmful if inhaled, and cartridges may leak toxic materials.',
        'Television': 'CRT TVs contain lead in screens and cathode ray tubes. LED/LCD TVs have mercury in backlights. Both require specialized recycling to prevent environmental contamination.',
        'Washing Machine': 'Washing machines contain metals, plastics, and electronic components. They may also have refrigerants and oils that can pollute if not properly disposed.',
        'Player': 'Electronic players contain plastics, small amounts of heavy metals, and circuit boards. While moderately hazardous, proper recycling recovers valuable materials.',
        'Speaker': 'Speakers contain magnets, plastics, and wiring with small amounts of copper and other metals. Lower toxicity but still contribute to e-waste volume.'
    }
    return impacts.get(waste_type, 'This e-waste contains materials that require proper disposal to prevent environmental harm.')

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
# Enhanced CSS (keeping your original CSS)
# ============================================================
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&family=Space+Grotesk:wght@400;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
        margin: 0;
        padding: 0;
    }
    
    .stApp {
        background: linear-gradient(-45deg, #55883B, #9A6735, #55883B, #9A6735);
        background-size: 400% 400%;
        animation: gradientShift 15s ease infinite;
    }
    
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    .hero-container {
        text-align: center;
        padding: 4rem 2rem;
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(20px);
        border-radius: 30px;
        margin: 2rem 0;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .hero-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 4.5rem;
        font-weight: 800;
        color: white;
        margin-bottom: 1rem;
        animation: titleFloat 3s ease-in-out infinite;
        text-shadow: 2px 2px 8px rgba(0, 0, 0, 0.3);
    }
    
    @keyframes titleFloat {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
    }
    
    .hero-subtitle {
        color: rgba(255, 255, 255, 0.9);
        font-size: 1.5rem;
        font-weight: 300;
        margin-bottom: 3rem;
        line-height: 1.8;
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
    
    .stats-container {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 1.5rem;
        margin: 3rem 0;
    }
    
    .stat-card {
        background: linear-gradient(135deg, rgba(193, 232, 153, 0.3), rgba(85, 136, 59, 0.3));
        backdrop-filter: blur(10px);
        border: 1px solid rgba(193, 232, 153, 0.4);
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        transition: all 0.3s ease;
    }
    
    .stat-card:hover {
        transform: translateY(-10px);
        box-shadow: 0 20px 40px rgba(85, 136, 59, 0.4);
    }
    
    .stat-number {
        font-size: 2.5rem;
        font-weight: 800;
        color: #C1E899;
        margin-bottom: 0.5rem;
    }
    
    .stat-label {
        color: rgba(255, 255, 255, 0.95);
        font-size: 1rem;
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.5);
    }
    
    .feature-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(20px);
        border: 2px solid rgba(255, 255, 255, 0.1);
        border-radius: 25px;
        padding: 3rem;
        margin: 2rem 0;
        transition: all 0.4s ease;
        position: relative;
        overflow: hidden;
    }
    
    .feature-card::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: linear-gradient(45deg, transparent, rgba(255, 255, 255, 0.05), transparent);
        transform: rotate(45deg);
        transition: all 0.6s ease;
    }
    
    .feature-card:hover::before {
        left: 100%;
    }
    
    .feature-card:hover {
        transform: translateY(-5px);
        border-color: #C1E899;
        box-shadow: 0 15px 50px rgba(193, 232, 153, 0.3);
    }
    
    .feature-icon {
        font-size: 3.5rem;
        margin-bottom: 1.5rem;
    }
    
    .feature-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        color: white;
        margin-bottom: 1rem;
    }
    
    .feature-text {
        color: rgba(255, 255, 255, 0.95);
        font-size: 1.1rem;
        line-height: 1.8;
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.5);
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #55883B 0%, #9A6735 100%);
        color: white;
        border: none;
        border-radius: 50px;
        padding: 1rem 2.5rem;
        font-weight: 700;
        font-size: 1.1rem;
        transition: all 0.3s ease;
        box-shadow: 0 8px 25px rgba(85, 136, 59, 0.4);
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 35px rgba(85, 136, 59, 0.6);
    }
    
    .upload-container {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(20px);
        border: 3px dashed #C1E899;
        border-radius: 25px;
        padding: 3rem;
        text-align: center;
        margin: 2rem 0;
        transition: all 0.3s ease;
    }
    
    .upload-container:hover {
        border-color: #55883B;
        background: rgba(255, 255, 255, 0.08);
    }
    
    .prediction-container {
        background: linear-gradient(135deg, #55883B 0%, #9A6735 100%);
        border-radius: 25px;
        padding: 3rem;
        margin: 2rem 0;
        box-shadow: 0 15px 50px rgba(85, 136, 59, 0.5);
        animation: resultSlideIn 0.5s ease;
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
        color: rgba(255, 255, 255, 0.8);
        font-size: 1.2rem;
        margin-bottom: 1rem;
    }
    
    .prediction-class {
        font-size: 3rem;
        font-weight: 800;
        color: white;
        margin: 1rem 0;
        text-transform: uppercase;
        letter-spacing: 2px;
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
        background: linear-gradient(90deg, #C1E899, #E6F0DC);
        height: 100%;
        border-radius: 50px;
        transition: width 1s ease;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #333;
        font-weight: 700;
    }
    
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
    
    .impact-card {
        background: rgba(230, 240, 220, 0.95);
        border-radius: 20px;
        padding: 2rem;
        margin: 1.5rem 0;
        border-left: 5px solid #55883B;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
        transition: all 0.3s ease;
    }
    
    .impact-card:hover {
        transform: translateX(10px);
        box-shadow: 0 15px 40px rgba(85, 136, 59, 0.2);
    }
    
    .impact-icon {
        font-size: 2.5rem;
        margin-bottom: 1rem;
    }
    
    .impact-text {
        color: #333;
        font-size: 1.1rem;
        line-height: 1.8;
    }
    
    .section-header {
        font-family: 'Space Grotesk', sans-serif;
        color: white;
        font-size: 2.5rem;
        font-weight: 700;
        margin: 4rem 0 2rem 0;
        padding: 1.5rem;
        background: rgba(255, 255, 255, 0.05);
        border-radius: 20px;
        border-left: 8px solid #C1E899;
        backdrop-filter: blur(10px);
    }
    
    .footer {
        text-align: center;
        color: rgba(255, 255, 255, 0.6);
        padding: 3rem;
        margin-top: 5rem;
        font-size: 1rem;
        border-top: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    .stImage {
        border-radius: 20px;
        overflow: hidden;
        box-shadow: 0 15px 50px rgba(0, 0, 0, 0.3);
        transition: all 0.3s ease;
        max-height: 400px;
    }
    
    .stImage img {
        object-fit: cover;
        height: 400px;
        width: 100%;
    }
    
    .stImage:hover {
        transform: scale(1.02);
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.4);
    }
    </style>
""", unsafe_allow_html=True)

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
    st.markdown("""
        <div class='hero-container'>
            <div class='hero-icon'>♻️</div>
            <h1 class='hero-title'>E-RecycleNet - EfficientNet-Powered E-Waste Sorter</h1>
            <p class='hero-subtitle'>AI-Powered E-Waste Classification for a Sustainable Future<br>
            Leveraging Deep Learning to Combat the Global E-Waste Crisis</p>
        </div>
    """, unsafe_allow_html=True)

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

    col1, col2 = st.columns(2, gap="large")
    with col1:
        img_path1 = os.path.join(IMAGES_PATH, "ewaste_crisis.jpg")
        if os.path.exists(img_path1):
            st.image(img_path1, use_column_width=True)
        else:
            st.image("https://images.unsplash.com/photo-1629394168119-119b469d6bb8?auto=format&fit=crop&w=900&q=80&h=400", use_column_width=True)

    with col2:
        img_path2 = os.path.join(IMAGES_PATH, "ai_recycling.jpg")
        if os.path.exists(img_path2):
            st.image(img_path2, use_column_width=True)
        else:
            st.image("https://images.unsplash.com/photo-1581093588401-22f644c76c79?auto=format&fit=crop&w=900&q=80&h=400", use_column_width=True)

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

    st.markdown("<br><br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        subcol1, subcol2 = st.columns(2, gap="medium")
        with subcol1:
            if st.button("🔬 Technical Deep Dive", use_column_width=True, type="primary"):
                navigate_to('technical')
        with subcol2:
            if st.button("⚙️ Start Classification", use_column_width=True, type="primary"):
                navigate_to('classifier')

    st.markdown("<div class='footer'>© 2025 E-RecycleNet - EfficientNet-Powered E-Waste Sorter | Developed by Avanti Sangai And Sanket Shende</div>", unsafe_allow_html=True)

# ============================================================
# ⚙️ CLASSIFIER PAGE WITH MYSQL
# ============================================================
elif st.session_state.current_page == 'classifier':
    if st.button("← Back to Home", type="secondary"):
        navigate_to('home')
    
    st.markdown("""
        <div class='hero-container'>
            <div class='hero-icon'>⚙️</div>
            <h1 class='hero-title'>E-Waste Classifier</h1>
            <p class='hero-subtitle'>Upload an image to identify e-waste type, assess environmental hazard, and receive RRR recommendations from database</p>
        </div>
    """, unsafe_allow_html=True)

    # Display database connection status
    conn_test = create_db_connection()
    if conn_test:
        st.success("✅ Connected to MySQL Database (erecyclenet_db)")
        conn_test.close()
    else:
        st.error("❌ Failed to connect to database. Please check your connection settings.")

    st.markdown("<div class='upload-container'>", unsafe_allow_html=True)
    st.markdown("### 📸 Upload E-Waste Image")
    uploaded_file = st.file_uploader("Drag and drop or click to upload", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded_file and model:
        image = Image.open(uploaded_file).convert("RGB")
        st.markdown("<div style='max-width: 600px; margin: 0 auto;'>", unsafe_allow_html=True)
        st.image(image, use_column_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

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

        # Map model predictions to database waste types
        waste_type_mapping = {
            'Battery': 'Battery',
            'Keyboard': 'Keyboard',
            'Microwave': 'Microwave',
            'Mobile': 'Mobile',
            'Mouse': 'Mouse',
            'Printer': 'Printer',
            'Speaker': 'Player',  # Map Speaker to Player in DB
            'Switch': 'PCB',      # Map Switch to PCB in DB
            'Television': 'Television',
            'WashingMachine': 'Washing Machine'
        }
        
        db_waste_type = waste_type_mapping.get(predicted_class, predicted_class)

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

        st.markdown("<h2 class='section-header'>📊 Classification Probabilities</h2>", unsafe_allow_html=True)
        st.bar_chart(dict(zip(class_names, predictions[0])))

        # Fetch data from MySQL
        st.markdown("<h2 class='section-header'>🌿 Environmental Impact Assessment</h2>", unsafe_allow_html=True)
        
        with st.spinner("🔄 Fetching data from database..."):
            ewaste_data = get_ewaste_info(db_waste_type)
        
        if ewaste_data:
            hazard_class = f"hazard-{ewaste_data['hazard_level'].lower()}"
            
            # Hazard Level Badge
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                st.markdown(f"""
                    <div style='text-align: center;'>
                        <div class='hazard-badge {hazard_class}'>
                            ⚠️ {ewaste_data['hazard_level']} Hazard Level
                        </div>
                    </div>
                """, unsafe_allow_html=True)
            
            # Impact Description
            st.markdown(f"""
                <div class='impact-card'>
                    <div class='impact-icon'>🌍</div>
                    <div class='impact-text'>{ewaste_data['impact']}</div>
                </div>
            """, unsafe_allow_html=True)
            
            # RRR Recommendations from MySQL Database
            st.markdown("<h2 class='section-header'>♻️ RRR Implementation Guide (From Database)</h2>", unsafe_allow_html=True)
            st.markdown("<p style='color: rgba(255,255,255,0.8); font-size: 1.1rem; margin-bottom: 2rem;'>Follow these strategies from our database to Reduce, Reuse, and Recycle this e-waste responsibly:</p>", unsafe_allow_html=True)
            
            # Display Reduce strategy
            st.markdown(f"""
                <div class='impact-card'>
                    <div class='impact-icon'>🌱</div>
                    <div class='impact-text'><strong>REDUCE:</strong> {ewaste_data['Reduce']}</div>
                </div>
            """, unsafe_allow_html=True)
            
            # Display Reuse strategy
            st.markdown(f"""
                <div class='impact-card'>
                    <div class='impact-icon'>♻️</div>
                    <div class='impact-text'><strong>REUSE:</strong> {ewaste_data['Reuse']}</div>
                </div>
            """, unsafe_allow_html=True)
            
            # Display Recycle strategy
            st.markdown(f"""
                <div class='impact-card'>
                    <div class='impact-icon'>🔄</div>
                    <div class='impact-text'><strong>RECYCLE:</strong> {ewaste_data['Recycle']}</div>
                </div>
            """, unsafe_allow_html=True)
            
            # Database source indicator
            st.info("💾 Data source: MySQL Database (erecyclenet_db.t_ewaste_info)")
            
        else:
            st.warning(f"⚠️ No RRR data found in database for '{db_waste_type}'. Please check if the waste type exists in t_ewaste_info table.")
            st.info(f"🔍 Searched for: {db_waste_type}")

    else:
        st.markdown("""
            <div class='feature-card' style='text-align: center;'>
                <div class='feature-icon'>📤</div>
                <h3 class='feature-title'>Ready to Start?</h3>
                <p class='feature-text'>Upload an image of e-waste above to receive instant AI-powered classification, 
                hazard assessment, and environmental impact analysis fetched directly from MySQL database.</p>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='footer'>© 2025 E-RecycleNet - EfficientNet-Powered E-Waste Sorter | Developed by Avanti Sangai And Sanket Shende</div>", unsafe_allow_html=True)

# ============================================================
# 📊 TECHNICAL OVERVIEW PAGE (keeping your original)
# ============================================================
elif st.session_state.current_page == 'technical':
    if st.button("← Back to Home", type="secondary"):
        navigate_to('home')
    
    st.markdown("""
        <div class='hero-container'>
            <div class='hero-icon'>🔬</div>
            <h1 class='hero-title'>Technical Deep Dive</h1>
            <p class='hero-subtitle'>Model architecture, mathematical foundations, and performance metrics</p>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("<h2 class='section-header'>🏗️ Model Architecture</h2>", unsafe_allow_html=True)
    
    st.markdown("""
        <div class='tech-card'>
            <h3 class='tech-title'>EfficientNetB2 Architecture</h3>
            <div class='tech-content'>
                <p><strong>EfficientNet</strong> is a family of convolutional neural networks that achieve 
                state-of-the-art accuracy while being significantly more efficient than previous models. 
                It uses a compound scaling method that uniformly scales network width, depth, and resolution.</p>
                
                <br><p><strong>Key Specifications:</strong></p>
                <ul style='margin-left: 2rem; line-height: 2;'>
                    <li><strong>Base Model:</strong> EfficientNetB2 (pre-trained on ImageNet)</li>
                    <li><strong>Input Shape:</strong> 260 × 260 × 3 (RGB images)</li>
                    <li><strong>Total Parameters:</strong> ~9.1 million</li>
                    <li><strong>Trainable Parameters:</strong> ~7.8 million (last 30 layers fine-tuned)</li>
                    <li><strong>Output Classes:</strong> 10 e-waste categories</li>
                </ul>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
        <div class='tech-card'>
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
        </div>
    """, unsafe_allow_html=True)

    st.markdown("<h2 class='section-header'>🎯 Training Strategy</h2>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        st.markdown("""
            <div class='tech-card'>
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
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class='tech-card'>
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
                    
                    This loss function penalizes incorrect classifications, 
                    pushing the model to output high probabilities for 
                    correct classes.</p>
                </div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<h2 class='section-header'>🏆 Final Results</h2>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3, gap="large")
    
    with col1:
        st.markdown("""
            <div class='stat-card'>
                <div class='stat-number'>96.2%</div>
                <div class='stat-label'>Test Accuracy</div>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class='stat-card'>
                <div class='stat-number'>97.8%</div>
                <div class='stat-label'>Average Precision</div>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
            <div class='stat-card'>
                <div class='stat-number'>96.2%</div>
                <div class='stat-label'>Average Recall</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='footer'>© 2025 E-RecycleNet - EfficientNet-Powered E-Waste Sorter | Developed by Avanti Sangai And Sanket Shende</div>", unsafe_allow_html=True)
