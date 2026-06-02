#!/usr/bin/env python3
"""
Automated unit verification for the Project 2 classification pipeline.
Runs all pipeline stages, checks for data leakage, and ensures outputs are correctly written.
"""

import os
import sys

# Add directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Prevent UnicodeEncodeError on Windows terminal
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from main import IrisDataPipeline, PipelineComplianceValidator

def run_verification():
    print("====================================================")
    print("🧪 RUNNING COMPONENT VERIFICATION")
    print("====================================================")
    
    # 1. Initialize pipeline
    print("\n1. Initializing Data Pipeline...")
    pipeline = IrisDataPipeline()
    print("   [✓] Dataset loaded successfully.")
    
    # 2. Test model training and evaluation
    print("\n2. Training model with K=5...")
    pipeline.train_model(5)
    print("   [✓] Training complete.")
    pipeline.evaluate_model()
    
    # 3. Test custom sample classification
    print("\n3. Testing custom sample prediction...")
    # Predict Setosa-like flower
    pipeline.predict_custom_sample(5.1, 3.5, 1.4, 0.2)
    # Predict Virginica-like flower
    pipeline.predict_custom_sample(6.5, 3.0, 5.2, 2.0)
    
    # 4. Test hyperparameter tuning and plot generation
    print("\n4. Running hyperparameter tuning (Elbow Plot)...")
    pipeline.run_hyperparameter_tuning()
    
    # Check if plot was saved
    plot_path = "elbow_plot.png"
    if os.path.exists(plot_path):
        print(f"   [✓] Verified: '{plot_path}' generated successfully.")
    else:
        print(f"   [✗] Error: '{plot_path}' was not generated.")
        sys.exit(1)
        
    # 5. Run architecture compliance checks
    print("\n5. Running pipeline compliance checks...")
    validator = PipelineComplianceValidator(pipeline)
    validator.validate_architecture()
    
    print("\n====================================================")
    print("🎉 ALL PROGRAMMATIC COMPLIANCE VERIFICATIONS PASSED!")
    print("====================================================")

if __name__ == "__main__":
    run_verification()
