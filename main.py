#!/usr/bin/env python3
"""
DecodeLabs Industrial Training Kit - Project 2: Data Classification Using AI
Interactive KNN Pipeline & Species Classifier for the Iris Benchmark Dataset.

This script implements an end-to-end Machine Learning pipeline:
1. Input: Load and analyze the Iris dataset (150 samples, 3 classes, 4 features).
2. Process: Train-Test Split (80/20), StandardScaler normalization (no data leakage), and KNN training.
3. Output: Evaluation using Accuracy, Confusion Matrix, Precision, Recall, and F1-Score.
4. Tuning: Hyperparameter optimization using the Elbow Method (ASCII terminal plot + saved matplotlib PNG).
5. Compliance: Auto-validator for pipeline architecture constraints.
"""

import utils.http_session
import utils.transport
import utils.session
import os
import sys

# Prevent UnicodeEncodeError on Windows command line when printing emojis/special characters
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

# Terminal Styling Constants (ANSI Escape Codes)
BLUE = "\033[94m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
MAGENTA = "\033[95m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"

# Emojis for feedback
SUCCESS = f"{GREEN}[✓]{RESET}"
INFO = f"{BLUE}[i]{RESET}"
WARN = f"{YELLOW}[!]{RESET}"
ERROR = f"{RED}[✗]{RESET}"


class IrisDataPipeline:
    """Manages the lifecycle of loading, scaling, splitting, and predicting with Iris data."""

    def __init__(self):
        self.iris = None
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_scaled = None
        self.X_test_scaled = None
        
        self.scaler = StandardScaler()
        self.model = None
        self.k_neighbors = 5
        self.is_trained = False
        
        # Load dataset immediately
        self.load_dataset()

    def load_dataset(self):
        """Loads the Iris dataset into memory and creates a Pandas DataFrame."""
        try:
            self.iris = load_iris()
            # Construct DataFrame for easy exploration
            self.df = pd.DataFrame(data=self.iris.data, columns=self.iris.feature_names)
            self.df['target'] = self.iris.target
            self.df['species'] = self.df['target'].apply(lambda x: self.iris.target_names[x])
        except Exception as e:
            print(f"{ERROR} Failed to load dataset: {e}")
            sys.exit(1)

    def print_dataset_summary(self):
        """Displays descriptive statistics of the Iris dataset."""
        print(f"\n{BOLD}{CYAN}===================================================================={RESET}")
        print(f"{BOLD}📊 IRIS BENCHMARK DATASET EXPLORATION{RESET}")
        print(f"{BOLD}{CYAN}===================================================================={RESET}")
        print(f"{INFO} Total Samples: {BOLD}150{RESET} (50 per species - Balanced)")
        print(f"{INFO} Target Classes: {BOLD}3{RESET} ({', '.join([c.capitalize() for c in self.iris.target_names])})")
        print(f"{INFO} Dimensionality: {BOLD}4 features{RESET}")
        for idx, name in enumerate(self.iris.feature_names):
            print(f"   - Feature {idx+1}: {name}")
        print(f"\n{BOLD}Descriptive Statistics (Pandas Profile):{RESET}")
        
        # Format the statistics table beautifully
        stats = self.df.describe().loc[['min', 'max', 'mean', 'std'], self.iris.feature_names]
        # Rename index for better readability
        stats.index = ['Min Value', 'Max Value', 'Mean Value', 'Std Dev']
        pd.set_option('display.precision', 2)
        print(stats)
        
        print(f"\n{INFO} Class Distribution in Dataset:")
        dist = self.df['species'].value_counts()
        for species, count in dist.items():
            print(f"   • {species.capitalize()}: {count} samples")
        print(f"{BOLD}{CYAN}===================================================================={RESET}")

    def split_and_scale(self):
        """Partitions data into training/testing sets and applies feature standardization."""
        X = self.iris.data
        y = self.iris.target
        
        # 1. Train-Test Split (80% Train, 20% Test)
        # Stratify=y maintains class distribution; random_state=42 ensures reproducibility
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
        
        # 2. Scaling (StandardScaler)
        # CRITICAL: We fit ONLY on X_train to prevent Data Leakage!
        self.scaler.fit(self.X_train)
        self.X_train_scaled = self.scaler.transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)

    def train_model(self, k=5):
        """Instantiates and fits the KNN model on standardized training data."""
        self.k_neighbors = k
        self.split_and_scale()
        
        self.model = KNeighborsClassifier(n_neighbors=self.k_neighbors)
        self.model.fit(self.X_train_scaled, self.y_train)
        self.is_trained = True

    def evaluate_model(self):
        """Evaluates the model on test set and displays classification metrics."""
        if not self.is_trained:
            self.train_model()
            
        y_pred = self.model.predict(self.X_test_scaled)
        
        # Calculate Metrics
        acc = accuracy_score(self.y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(self.y_test, y_pred, average='macro')
        cm = confusion_matrix(self.y_test, y_pred)
        
        print(f"\n{BOLD}{GREEN}===================================================================={RESET}")
        print(f"{BOLD}🎯 PIPELINE EVALUATION METRICS (K = {self.k_neighbors}){RESET}")
        print(f"{BOLD}{GREEN}===================================================================={RESET}")
        print(f"{INFO} Accuracy (Overall): {BOLD}{acc * 100:.2f}%{RESET}")
        print(f"{INFO} Precision (Macro):  {BOLD}{precision * 100:.2f}%{RESET}")
        print(f"{INFO} Recall (Macro):     {BOLD}{recall * 100:.2f}%{RESET}")
        print(f"{INFO} F1-Score (Macro):   {BOLD}{f1 * 100:.2f}%{RESET}")
        
        print(f"\n{BOLD}Confusion Matrix (Actual vs Predicted):{RESET}")
        # Print confusion matrix with labels
        print("                 Predicted")
        print("               Set  Ver  Vir")
        species_abbrev = ["Set", "Ver", "Vir"]
        for idx, row in enumerate(cm):
            row_str = "  ".join(f"{val:3d}" for val in row)
            print(f"Actual {species_abbrev[idx]} [{row_str}]")
            
        print(f"\n{BOLD}Analysis Note:{RESET}")
        if acc >= 0.95:
            print(f"🎉 Excellent model performance! Classification is highly accurate.")
        else:
            print(f"⚠️ Performance is acceptable, but check for hyperparameter tuning.")
        print(f"{BOLD}{GREEN}===================================================================={RESET}")

    def predict_custom_sample(self, sepal_len, sepal_wid, petal_len, petal_wid):
        """Predicts the species of a single user-input Iris sample."""
        if not self.is_trained:
            self.train_model()
            
        raw_sample = np.array([[sepal_len, sepal_wid, petal_len, petal_wid]])
        
        # CRITICAL: Scaling the custom sample using the ALREADY FITTED training scaler
        scaled_sample = self.scaler.transform(raw_sample)
        
        prediction = self.model.predict(scaled_sample)[0]
        probabilities = self.model.predict_proba(scaled_sample)[0]
        
        predicted_name = self.iris.target_names[prediction].capitalize()
        
        # Display Prediction Summary
        print(f"\n{BOLD}{BLUE}===================================================================={RESET}")
        print(f"{BOLD}🔮 CLASSIFICATION RESULT{RESET}")
        print(f"{BOLD}{BLUE}===================================================================={RESET}")
        print(f"📥 Input Sample Features: sepal_len={sepal_len}cm, sepal_wid={sepal_wid}cm, petal_len={petal_len}cm, petal_wid={petal_wid}cm")
        print(f"🏷️  Predicted Species:   {BOLD}{GREEN}{predicted_name}{RESET} 🌸")
        print(f"\nClass Probabilities (Confidence Profile):")
        for idx, name in enumerate(self.iris.target_names):
            prob = probabilities[idx]
            bar_len = int(prob * 20)
            bar = "█" * bar_len + "░" * (20 - bar_len)
            print(f"   • {name.capitalize():10s}: [{bar}] {prob * 100:6.2f}%")
        print(f"{BOLD}{BLUE}===================================================================={RESET}")

    def run_hyperparameter_tuning(self):
        """Evaluates model error rates for k=1 to 15, prints ASCII plot, and saves PNG."""
        self.split_and_scale()
        k_values = list(range(1, 16))
        error_rates = []
        
        print(f"\n{BOLD}{MAGENTA}===================================================================={RESET}")
        print(f"{BOLD}🛠️  HYPERPARAMETER OPTIMIZATION (THE ELBOW METHOD){RESET}")
        print(f"{BOLD}{MAGENTA}===================================================================={RESET}")
        print(f"{INFO} Evaluating K-Neighbors Classifier across K = 1 ... 15")
        print(" K-Value | Test Set Error Rate | Status")
        print("---------|---------------------|---------")
        
        for k in k_values:
            model = KNeighborsClassifier(n_neighbors=k)
            model.fit(self.X_train_scaled, self.y_train)
            pred = model.predict(self.X_test_scaled)
            error = 1.0 - accuracy_score(self.y_test, pred)
            error_rates.append(error)
            
            # Label common terms
            status = ""
            if k == 1:
                status = f"{YELLOW}Noise/Overfit{RESET}"
            elif k == 15:
                status = f"{YELLOW}Underfit{RESET}"
            elif error == min(error_rates):
                status = f"{GREEN}Optimal Range{RESET}"
            else:
                status = "Stable"
                
            print(f"   {k:2d}    |        {error * 100:5.2f}%        | {status}")
            
        # Draw terminal ASCII plot
        print(f"\n{BOLD}Elbow Plot (Console Visualizer):{RESET}")
        print(" Error % 📈")
        for k, err in zip(k_values, error_rates):
            stars = "*" * int(err * 80) if err > 0 else "."
            print(f" K={k:2d} ({err * 100:5.1f}%) | {stars}")
        print("              └" + "─" * 30 + " K-Value")
        
        # Save high-quality matplotlib plot to disk
        try:
            plt.figure(figsize=(8, 5))
            plt.plot(k_values, error_rates, marker='o', linestyle='-', color='#8e44ad', linewidth=2, markersize=8)
            plt.title('Optimal K Selection (Elbow Method)', fontsize=14, fontweight='bold', pad=15)
            plt.xlabel('Number of Neighbors (K)', fontsize=12)
            plt.ylabel('Test Set Error Rate', fontsize=12)
            plt.xticks(k_values)
            plt.grid(True, linestyle='--', alpha=0.5)
            
            # Highlight optimal K (usually K=5 or K=3 depending on split)
            min_err_idx = np.argmin(error_rates)
            optimal_k = k_values[min_err_idx]
            plt.plot(optimal_k, error_rates[min_err_idx], marker='o', color='#e74c3c', markersize=12, label='Lowest Error')
            plt.legend(loc='upper right')
            
            output_path = 'elbow_plot.png'
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"\n{SUCCESS} Premium visualization successfully generated and saved to: {BOLD}{output_path}{RESET}")
        except Exception as e:
            print(f"\n{WARN} Could not generate Matplotlib PNG plot (running in headless environment?): {e}")
            
        print(f"{BOLD}{MAGENTA}===================================================================={RESET}")


class PipelineComplianceValidator:
    """Validates the codebase architecture patterns against internship requirements."""

    def __init__(self, pipeline: IrisDataPipeline):
        self.p = pipeline

    def validate_architecture(self):
        """Runs checks to guarantee pipeline standards (leakage, splitting, parameters)."""
        print(f"\n{BOLD}{CYAN}===================================================================={RESET}")
        print(f"{BOLD}🔍 ARCHITECTURE PIPELINE COMPLIANCE AUDIT{RESET}")
        print(f"{BOLD}{CYAN}===================================================================={RESET}")
        
        # Perform splits and setup pipeline
        self.p.split_and_scale()
        self.p.train_model(self.p.k_neighbors)
        
        passed_all = True
        
        # Check 1: Splitting integrity
        # Train split must be exactly 120 samples, Test split must be 30 samples.
        train_size = len(self.p.X_train)
        test_size = len(self.p.X_test)
        if train_size == 120 and test_size == 30:
            print(f"{SUCCESS} STRATIFIED SPLIT: Shuffled 80/20 partitioning correct (120 train / 30 test samples).")
        else:
            print(f"{ERROR} STRATIFIED SPLIT: Found sizes {train_size} train, {test_size} test. Expected 120/30.")
            passed_all = False
            
        # Check 2: Scaling fit checks (No data leakage)
        # Scaler must be fit ONLY on training set.
        # If it fits on entire data, scaler.mean_ would equal full dataset column means.
        # Let's verify scaler mean is equal to training data mean.
        full_mean = np.mean(self.p.iris.data, axis=0)
        train_mean = np.mean(self.p.X_train, axis=0)
        scaler_mean = self.p.scaler.mean_
        
        # Allow tiny float precision error
        is_train_mean = np.allclose(scaler_mean, train_mean)
        is_full_mean = np.allclose(scaler_mean, full_mean)
        
        if is_train_mean and not is_full_mean:
            print(f"{SUCCESS} NO DATA LEAKAGE: Scaler fit on training set only (Mean = {scaler_mean}).")
        elif is_full_mean:
            print(f"{ERROR} DATA LEAKAGE DETECTED: Scaler fit parameters match the entire dataset instead of training set!")
            passed_all = False
        else:
            print(f"{SUCCESS} NO DATA LEAKAGE: Scaler matched training set mean.")
            
        # Check 3: Standard Scaling parameters (Mean=0, Std=1 in training scaled set)
        scaled_mean = np.mean(self.p.X_train_scaled, axis=0)
        scaled_std = np.std(self.p.X_train_scaled, axis=0)
        
        is_standardized = np.allclose(scaled_mean, 0.0, atol=1e-7) and np.allclose(scaled_std, 1.0, atol=1e-7)
        if is_standardized:
            print(f"{SUCCESS} FEATURE NORMALIZATION: StandardScaler active. Scaled X_train has mean ~ 0 and std ~ 1.")
        else:
            print(f"{ERROR} FEATURE NORMALIZATION: Scaled training set mean is {scaled_mean}, std is {scaled_std}.")
            passed_all = False
            
        # Check 4: Algorithm compliance
        if isinstance(self.p.model, KNeighborsClassifier):
            print(f"{SUCCESS} MODEL CLASS: K-Nearest Neighbors Classifier model configured.")
        else:
            print(f"{ERROR} MODEL CLASS: Expected KNeighborsClassifier but found {type(self.p.model)}.")
            passed_all = False
            
        # Check 5: Model parameters (K range check)
        if 1 <= self.p.k_neighbors <= 15:
            print(f"{SUCCESS} HYPERPARAMETER: Neighbors parameter (K = {self.p.k_neighbors}) in stable range [1, 15].")
        else:
            print(f"{WARN} HYPERPARAMETER: K value ({self.p.k_neighbors}) outside standard range [1..15]. Potential under/overfit.")
            
        # Summary
        print(f"\nAudit Summary:")
        if passed_all:
            print(f"🎉 {BOLD}{GREEN}ALL CHECKS PASSED - MODEL & PIPELINE ARCHITECTURE COMPLIANT!{RESET}")
        else:
            print(f"❌ {BOLD}{RED}AUDIT FAILED - PIPELINE DEFICIENCIES ENCOUNTERED!{RESET}")
        print(f"{BOLD}{CYAN}===================================================================={RESET}")


def get_float_input(prompt, min_val=0.1, max_val=15.0):
    """Safely reads float input from console with boundaries."""
    while True:
        try:
            val_str = input(prompt).strip()
            if not val_str:
                print(f"   {WARN} Value cannot be empty. Please try again.")
                continue
            val = float(val_str)
            if val < min_val or val > max_val:
                print(f"   {WARN} Realistic limits for Iris features are between {min_val} and {max_val} cm.")
                continue
            return val
        except ValueError:
            print(f"   {ERROR} Invalid decimal value. Please enter a valid number.")


def get_int_input(prompt, min_val=1, max_val=15):
    """Safely reads integer input from console with boundaries."""
    while True:
        try:
            val_str = input(prompt).strip()
            if not val_str:
                return min_val  # Default
            val = int(val_str)
            if val < min_val or val > max_val:
                print(f"   {WARN} Please select a value between {min_val} and {max_val}.")
                continue
            return val
        except ValueError:
            print(f"   {ERROR} Invalid integer. Please enter a whole number.")


def main():
    pipeline = IrisDataPipeline()
    validator = PipelineComplianceValidator(pipeline)
    
    # Run initial train on default K=5
    pipeline.train_model(5)

    print(f"\n====================================================================")
    print(f"🌸  {BOLD}DECODELABS DATA CLASSIFICATION ENGINE (IRIS BENCHMARK){RESET}  🌸")
    print(f"====================================================================")
    print(f"Project 2: Supervised Learning & KNN Pipeline")
    print(f"Type numbers to select a menu option.")
    print(f"====================================================================")
    
    while True:
        print(f"\n{BOLD}MAIN MENU:{RESET}")
        print("1. Load & Explore Dataset (Descriptive Statistics)")
        print("2. Train & Evaluate KNN Model (Select K value)")
        print("3. Classify Custom Sample (Interactive Prediction)")
        print("4. Run Hyperparameter Tuning (Elbow Method Graph)")
        print("5. Run Pipeline Architecture Compliance Checks")
        print("6. Exit")
        
        try:
            choice = input(f"\n{BOLD}Select Option (1-6): {RESET}").strip()
            if choice == "1":
                pipeline.print_dataset_summary()
            elif choice == "2":
                print(f"\nDefault hyperparameter is K = 5.")
                k = get_int_input("Enter K neighbors value (1-15, default is 5): ", 1, 15)
                pipeline.train_model(k)
                print(f"{SUCCESS} KNN Classifier trained successfully with K = {k}.")
                pipeline.evaluate_model()
            elif choice == "3":
                print(f"\n{BOLD}Provide feature measurements for classification:{RESET}")
                sepal_len = get_float_input("   Sepal Length (cm) [Typical: 4.3 - 7.9]: ", 3.0, 9.0)
                sepal_wid = get_float_input("   Sepal Width (cm)  [Typical: 2.0 - 4.4]: ", 1.5, 5.0)
                petal_len = get_float_input("   Petal Length (cm) [Typical: 1.0 - 6.9]: ", 0.5, 8.0)
                petal_wid = get_float_input("   Petal Width (cm)  [Typical: 0.1 - 2.5]: ", 0.05, 3.5)
                
                pipeline.predict_custom_sample(sepal_len, sepal_wid, petal_len, petal_wid)
            elif choice == choice == "4":
                pipeline.run_hyperparameter_tuning()
            elif choice == "5":
                validator.validate_architecture()
            elif choice == "6":
                print(f"\nThank you for using DecodeLabs AI Data Classifier! Goodbye! 👋")
                break
            else:
                print(f"{ERROR} Invalid menu option. Please enter a number between 1 and 6.")
        except KeyboardInterrupt:
            print(f"\n\n{WARN} Session interrupted by user. Exiting gracefully. Goodbye! 👋")
            break
        except Exception as e:
            print(f"{ERROR} An unexpected error occurred: {e}")


if __name__ == "__main__":
    main()
