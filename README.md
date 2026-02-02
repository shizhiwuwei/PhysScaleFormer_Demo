# PhysScaleFormer: Minimal Reproducible Demo Kit

## 1. Overview
This package serves as the **Supplementary Material** for the manuscript:
> **"PhysScaleFormer: A multiscale physics-enhanced deep learning framework for real-time dynamic response prediction in vibratory truss structures"**

It is designed to demonstrate the reproducibility of the proposed framework and the validity of the physics-informed constraints (Eq. 16).

## 2. Contents
* `dataset/`: Contains a representative sample from the study (Wind Speed=20m/s, Angle=90°, Area=100%).
    * Includes input wind load, structural parameters, and ground-truth displacement responses.
* `code/`: Contains the complete PyTorch implementation of the PhysScaleFormer architecture.
    * `model_architecture.py`: The core model (Modules 1-4).
    * `physics_loss.py`: Physics-informed and uncertainty-weighted loss functions (Modules 5-6).
    * `main_demo.py`: The execution script for demonstration.

## 3. System Requirements
* **Python**: 3.8 or higher
* **Libraries**: `torch`, `numpy`, `pandas`, `matplotlib`, `scikit-learn`
* **Hardware**: CPU is sufficient for this demo; GPU will be used if available.

## 4. How to Run
We have provided a one-click execution script to verify the model's performance on the sample data.

1.  Open a terminal or command prompt.
2.  Navigate to the `code` directory:
    ```bash
    cd code
    ```
3.  Run the demo script:
    ```bash
    python main_demo.py
    ```

## 5. Expected Results
Upon running the script, you will observe a **Two-Stage Training Process**:

* **Stage 1 (Pre-training):** The model focuses on learning the data patterns (MSE Loss) using a standard optimizer. This ensures the model captures the structural vibration waveform.
* **Stage 2 (Physics Fine-tuning):** The optimizer is reset, and the **Uncertainty-Weighted Adaptive Loss (Module 6)** is activated. You will see the `Phys` loss component converging, validating the feasibility of the physical constraints defined in Eq. 16.

**Final Output:**
* The script will print the training logs and the final **R2 Score** (Expected > 0.95).
* A comparison plot (`P3U3_Prediction_Comparison.png`) will be saved in the `output/` directory, visualizing the match between the prediction and the Ground Truth (FEM).

## 6. Note on Data Privacy
Due to intellectual property and commercial restrictions mentioned in the manuscript, the full dataset (1,440 samples) cannot be included. This Demo Kit provides a sanitized, single-condition sample to sufficiently validate the code's functionality and the model's learning capability.

## 7. Simplification Note for the Demo Kit
To ensure this Demo Kit is lightweight, executable on standard CPUs, and easy to review, we have provided a **"Lite" version** of the PhysScaleFormer framework. While preserving the core architecture and physics-informed constraints, the following complex modules have been simplified for this demonstration:

1.  **Input Alignment:** A standard concatenation-based fusion is used instead of the full physics-guided attention map to reduce computational overhead on the single sample.
2.  **Feature Routing:** The dynamic routing uses a standard multi-head attention mechanism. The curvature-sensitive weighting is omitted as it requires batch statistics from the full dataset to be effective.
3.  **Transformer:** Standard positional encodings are used. The physics-embedded encodings described in the paper are proprietary and omitted to protect intellectual property (IP), as stated in the response letter.
4.  **Training Schedule:** A robust two-stage strategy (Pre-training + Fine-tuning) is implemented specifically for this single-sample demo to ensure convergence, which differs from the multi-stage curriculum learning used for the full dataset.

**Note:** These simplifications do NOT affect the verification of the core scientific contribution: **the feasibility of the Physics-Informed Residual Loss (Eq. 16) and its convergence behaviors.**