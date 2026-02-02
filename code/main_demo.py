import torch
import torch.nn as nn
import torch.optim as optim
import os
import numpy as np
import matplotlib.pyplot as plt

from data_utils import load_demo_data
from model_architecture import PhysScaleFormer
from physics_loss import PhysicsResidualLoss, UncertaintyWeightedLoss
from physical_matrices import get_demo_matrices


def main():
    print("=======================================================")
    print("   PhysScaleFormer: Minimal Reproducible Demo Kit")
    print("   (Two-Stage Training Strategy for Convergence)")
    print("=======================================================")

    # 1. Environment Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on device: {device}")

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, '..', 'dataset')
    PLOT_DIR = os.path.join(BASE_DIR, '..', 'output')
    os.makedirs(PLOT_DIR, exist_ok=True)

    # 2. Data Loading
    print(f"Loading dataset from: {DATA_DIR} ...")
    data = load_demo_data(DATA_DIR)
    X_wind = data['wind'].to(device)
    X_bridge = data['bridge'].to(device)
    Y_true = data['target'].to(device)

    print(f"Data Loaded. Shape: Input={X_wind.shape}, Target={Y_true.shape}")

    # 3. Model Initialization (High Capacity)
    model = PhysScaleFormer(
        input_dim_wind=X_wind.shape[-1],
        input_dim_bridge=X_bridge.shape[-1],
        hidden_dim=128,
        output_dim=Y_true.shape[-1]
    ).to(device)

    # 4. Loss Components
    M, C, K = get_demo_matrices()
    phys_loss_fn = PhysicsResidualLoss(M, C, K, delta_t=0.1).to(device)
    adaptive_loss = UncertaintyWeightedLoss(num_tasks=2).to(device)
    data_loss_fn = nn.MSELoss()

    # ==========================================
    # STAGE 1: Pre-training (Data-Driven)
    # Objective: Minimize MSE to learn structural response waveforms.
    # ==========================================
    print("\n[STAGE 1] Pre-training with pure MSE (500 Epochs)...")

    optimizer_1 = optim.Adam(model.parameters(), lr=0.002)
    model.train()
    epochs_stage1 = 500

    for epoch in range(epochs_stage1):
        optimizer_1.zero_grad()
        Y_pred = model(X_wind, X_bridge)
        loss = data_loss_fn(Y_pred, Y_true)
        loss.backward()
        optimizer_1.step()

        if (epoch + 1) % 100 == 0:
            print(f"Stage 1 Epoch [{epoch + 1}/{epochs_stage1}] | MSE Loss: {loss.item():.6f}")

    print("Stage 1 Completed.")

    # ==========================================
    # STAGE 2: Physics-Informed Fine-tuning
    # Objective: Incorporate physical constraints (Eq. 16) via adaptive weighting.
    # Strategy: Optimizer reset with reduced learning rate.
    # ==========================================
    print("\n[STAGE 2] Fine-tuning with Adaptive Physics Loss (500 Epochs)...")

    optimizer_2 = optim.Adam(
        list(model.parameters()) + list(adaptive_loss.parameters()),
        lr=0.0001
    )

    epochs_stage2 = 500

    for epoch in range(epochs_stage2):
        optimizer_2.zero_grad()
        Y_pred = model(X_wind, X_bridge)

        loss_data = data_loss_fn(Y_pred, Y_true)
        loss_phys = phys_loss_fn(Y_pred, X_wind)
        loss_total = adaptive_loss(loss_data, loss_phys)

        loss_total.backward()
        optimizer_2.step()

        if (epoch + 1) % 100 == 0:
            w_data = torch.exp(-adaptive_loss.log_vars[0]).item()
            print(f"Stage 2 Epoch [{epoch + 1}/{epochs_stage2}] | "
                  f"Total: {loss_total.item():.4f} | "
                  f"MSE: {loss_data.item():.4f} | "
                  f"Phys: {loss_phys.item():.4f} | "
                  f"Data Weight: {w_data:.1f}")

    # 6. Validation and Plotting
    print("\nTraining Completed. Generating plots...")
    model.eval()
    with torch.no_grad():
        Y_pred_final = model(X_wind, X_bridge)
        scaler_y = data['scalers']['y']

        y_true_np = scaler_y.inverse_transform(Y_true.cpu().numpy()[0])
        y_pred_np = scaler_y.inverse_transform(Y_pred_final.cpu().numpy()[0])

        col_idx = 8  # Target: P3U3
        p3u3_true = y_true_np[:, col_idx]
        p3u3_pred = y_pred_np[:, col_idx]

        ss_res = np.sum((p3u3_true - p3u3_pred) ** 2)
        ss_tot = np.sum((p3u3_true - np.mean(p3u3_true)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        print(f"Final R2 Score for P3U3: {r2:.4f}")

        plt.figure(figsize=(10, 5))
        time_steps = np.arange(len(p3u3_true)) * 0.1
        plt.plot(time_steps, p3u3_true, 'k-', label='Ground Truth (FEM)', linewidth=1.5, alpha=0.8)
        plt.plot(time_steps, p3u3_pred, 'r--', label='PhysScaleFormer', linewidth=1.5)
        plt.title(f'Response Prediction (Node P3, Direction U3) | R^2={r2:.4f}')
        plt.xlabel('Time (s)')
        plt.ylabel('Displacement (mm)')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)

        save_path = os.path.join(PLOT_DIR, 'P3U3_Prediction_Comparison.png')
        plt.savefig(save_path, dpi=300)
        print(f"Plot saved to: {save_path}")

    print("=======================================================")
    print("Demo Completed Successfully.")
    print("=======================================================")


if __name__ == "__main__":
    main()