#!/usr/bin/env python3
"""
Quick test to verify model loading works with the updated paths.
"""
import os
import sys

# Add current directory to path for local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_paths():
    """Test that all paths are correct."""
    print("Testing path configuration...")
    
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(BASE_DIR)
    
    MODEL_PATH = os.path.join(PROJECT_ROOT, "BaselineCnnAndTransferModels", "models", "efficientnetb2_best.keras")
    PLOTS_PATH = os.path.join(PROJECT_ROOT, "BaselineCnnAndTransferModels", "plots")
    
    print(f"\n📁 Path Configuration:")
    print(f"  BASE_DIR: {BASE_DIR}")
    print(f"  PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"  MODEL_PATH: {MODEL_PATH}")
    print(f"  PLOTS_PATH: {PLOTS_PATH}")
    
    print(f"\n✓ Checking file existence:")
    print(f"  Model file exists: {os.path.exists(MODEL_PATH)} {'✓' if os.path.exists(MODEL_PATH) else '✗'}")
    print(f"  Plots directory exists: {os.path.exists(PLOTS_PATH)} {'✓' if os.path.exists(PLOTS_PATH) else '✗'}")
    
    return os.path.exists(MODEL_PATH)

def test_model_loading():
    """Test that the model can be loaded."""
    print("\n" + "="*60)
    print("Testing model loading...")
    
    try:
        import tensorflow as tf
        
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        PROJECT_ROOT = os.path.dirname(BASE_DIR)
        MODEL_PATH = os.path.join(PROJECT_ROOT, "BaselineCnnAndTransferModels", "models", "efficientnetb2_best.keras")
        
        print(f"Loading model from: {MODEL_PATH}")
        model = tf.keras.models.load_model(MODEL_PATH)
        
        print(f"\n✓ Model loaded successfully!")
        print(f"  Model name: {model.name}")
        print(f"  Input shape: {model.input_shape}")
        print(f"  Output shape: {model.output_shape}")
        print(f"  Total layers: {len(model.layers)}")
        
        return True
        
    except Exception as e:
        print(f"\n✗ Model loading failed: {e}")
        return False

if __name__ == "__main__":
    print("="*60)
    print("StreamLit App Path & Model Loading Test")
    print("="*60)
    
    # Test 1: Paths
    paths_ok = test_paths()
    
    # Test 2: Model loading (only if paths are OK)
    if paths_ok:
        model_ok = test_model_loading()
    else:
        print("\n⚠️ Skipping model loading test - model file not found")
        model_ok = False
    
    # Summary
    print("\n" + "="*60)
    print("Test Summary:")
    print(f"  Path configuration: {'PASS ✓' if paths_ok else 'FAIL ✗'}")
    print(f"  Model loading: {'PASS ✓' if model_ok else 'FAIL ✗'}")
    print("="*60)
    
    if paths_ok and model_ok:
        print("\n🎉 All tests passed! Your StreamLit app should now work.")
        print("\nRun your app with:")
        print("  streamlit run app.py")
        print("  or")
        print("  streamlit run app2.py")
    
    sys.exit(0 if (paths_ok and model_ok) else 1)
