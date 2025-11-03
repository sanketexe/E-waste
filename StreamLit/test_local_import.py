#!/usr/bin/env python3
"""
Test script to verify the local EfficientNetB2 implementation can be imported.
This requires TensorFlow to be installed in your environment.

Usage:
    python test_local_import.py
"""

import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_import():
    """Test that the local module can be imported."""
    print("Testing local EfficientNetB2 import...")
    try:
        from efficientnetb2_local import EfficientNetB2, preprocess_input
        print("✓ Successfully imported EfficientNetB2 and preprocess_input")
        return True
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False

def test_model_creation():
    """Test that a model can be created (without loading weights)."""
    print("\nTesting model creation...")
    try:
        from efficientnetb2_local import EfficientNetB2
        
        # Create a model without pretrained weights
        model = EfficientNetB2(
            include_top=True,
            weights=None,  # Don't load ImageNet weights
            input_shape=(260, 260, 3),
            classes=10  # Custom number of classes
        )
        print(f"✓ Model created successfully")
        print(f"  - Model name: {model.name}")
        print(f"  - Input shape: {model.input_shape}")
        print(f"  - Output shape: {model.output_shape}")
        print(f"  - Total parameters: {model.count_params():,}")
        return True
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("Local EfficientNetB2 Implementation Test")
    print("=" * 60)
    
    # Test 1: Import
    import_success = test_import()
    
    # Test 2: Model creation (only if import succeeded)
    if import_success:
        model_success = test_model_creation()
    else:
        model_success = False
        print("\nSkipping model creation test due to import failure.")
    
    # Summary
    print("\n" + "=" * 60)
    print("Test Summary:")
    print(f"  Import test: {'PASS' if import_success else 'FAIL'}")
    print(f"  Model creation test: {'PASS' if model_success else 'FAIL'}")
    print("=" * 60)
    
    sys.exit(0 if (import_success and model_success) else 1)
