import os
import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler


def read_csv_safe(file_path):
    """
    Robust CSV reader handling multiple encodings (UTF-8, GBK, ISO-8859-1).
    """
    try:
        return pd.read_csv(file_path, encoding='utf-8')
    except UnicodeDecodeError:
        try:
            return pd.read_csv(file_path, encoding='gbk')
        except UnicodeDecodeError:
            return pd.read_csv(file_path, encoding='ISO-8859-1')


def load_demo_data(base_dir):
    """
    Loads the representative sample: Speed=20m/s, Angle=90 deg, Area=100%.
    Performs standardization (Zero Mean, Unit Variance).
    """
    # File paths
    file_disp = os.path.join(base_dir, "Displacements-Speed20_Angle90_Area100.csv")
    file_wind = os.path.join(base_dir, "Wind Speed-20.csv")
    file_cond = os.path.join(base_dir, "Condition Parameters-Speed20_Angle90_Area100.csv")

    # 1. Condition Parameters (P)
    df_cond = read_csv_safe(file_cond)
    cond_params = df_cond.iloc[0, 5:8].values.astype(float)

    # 2. Wind Load (U)
    df_wind = read_csv_safe(file_wind)
    wind_data = df_wind.iloc[:, [0, 1]].values.astype(float)

    # 3. Displacement Response (Y)
    df_disp = read_csv_safe(file_disp)
    disp_data = df_disp.iloc[:, 1:].values.astype(float)

    # Sequence alignment
    seq_len = min(len(wind_data), len(disp_data))
    wind_data = wind_data[:seq_len]
    disp_data = disp_data[:seq_len]

    # Batch construction (Batch Size = 1)
    X_bridge = np.tile(cond_params, (seq_len, 1))[np.newaxis, :, :]
    X_wind = wind_data[np.newaxis, :, :]
    Y_true = disp_data[np.newaxis, :, :]

    # Standardization
    scaler_u = StandardScaler()
    scaler_y = StandardScaler()

    X_wind_s = scaler_u.fit_transform(X_wind[0]).reshape(1, seq_len, -1)
    Y_true_s = scaler_y.fit_transform(Y_true[0]).reshape(1, seq_len, -1)

    # Handle static bridge parameters (avoid division by zero)
    bridge_mean = np.mean(X_bridge[0], axis=0)
    bridge_std = np.std(X_bridge[0], axis=0)
    bridge_std[bridge_std == 0] = 1.0
    X_bridge_s = ((X_bridge[0] - bridge_mean) / bridge_std).reshape(1, seq_len, -1)

    return {
        'wind': torch.FloatTensor(X_wind_s),
        'bridge': torch.FloatTensor(X_bridge_s),
        'target': torch.FloatTensor(Y_true_s),
        'scalers': {'y': scaler_y}
    }