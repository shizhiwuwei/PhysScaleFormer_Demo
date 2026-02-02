import numpy as np


def get_demo_matrices():
    """
    Computes system matrices (Mass, Damping, Stiffness) for the representative node.
    Target: Node 8, Z-direction.
    """
    # ==========================================
    # Physical Parameters (Scaled)
    # ==========================================
    # Scaling factor for numerical stability in gradient descent
    SCALE_FACTOR = 1e-6

    # 1. Mass Matrix (Lumped Mass)
    density = 7.85e-6  # kg/mm^3
    area = 15700.0  # mm^2
    length = 3940.0  # mm

    M = (density * area * length) * SCALE_FACTOR

    # 2. Stiffness Matrix (Axial approximation)
    E = 210 * 1e3  # Elastic Modulus (MPa)
    K = ((E * area) / length) * SCALE_FACTOR

    # 3. Damping Matrix (Rayleigh Damping)
    # C = alpha * M + beta * K
    alpha = 0.05
    beta = 0.02
    C = alpha * M + beta * K

    return float(M), float(C), float(K)