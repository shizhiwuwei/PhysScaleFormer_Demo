import torch
import torch.nn as nn


# ==========================================
# Module 5: Physics-Informed Constraint
# (Ref: Section 2.5, Eq. 16)
# ==========================================
class PhysicsResidualLoss(nn.Module):
    def __init__(self, M, C, K, delta_t=0.1):
        super(PhysicsResidualLoss, self).__init__()
        self.M = M
        self.C = C
        self.K = K
        self.delta_t = delta_t

    def forward(self, u_pred, F_load):
        """
        Calculates the residual of the governing equation: Ma + Cv + Ku - F = 0
        """
        # Extract displacement for Node P3 (Z-direction)
        u = u_pred[:, :, -1]

        # Approximate wind force from normalized wind speed
        # F ~ U^2 (Scaled for numerical stability)
        wind_speed = F_load[:, :, 1] if F_load.shape[-1] > 1 else F_load.squeeze(-1)
        F_approx = 0.01 * torch.sign(wind_speed) * (wind_speed ** 2)

        # Central Difference Method for velocity (v) and acceleration (a)
        u_curr = u[:, 1:-1]
        F_mid = F_approx[:, 1:-1]

        v = (u[:, 2:] - u[:, :-2]) / (2 * self.delta_t)
        a = (u[:, 2:] - 2 * u[:, 1:-1] + u[:, :-2]) / (self.delta_t ** 2)

        residual = self.M * a + self.C * v + self.K * u_curr - F_mid
        return torch.mean(residual ** 2)


# ==========================================
# Module 6: Uncertainty-Weighted Adaptive Loss
# (Ref: Section 2.6, Kendall & Gal 2018)
# ==========================================
class UncertaintyWeightedLoss(nn.Module):
    def __init__(self, num_tasks=2):
        super(UncertaintyWeightedLoss, self).__init__()
        # Learnable log variances for homoscedastic uncertainty
        # Initialization prioritizes data-driven loss
        self.log_vars = nn.Parameter(torch.tensor([-4.0, 4.0]))

    def forward(self, loss_data, loss_phys):
        # L = (1/2sigma^2) * L_i + log(sigma)
        precision_data = torch.exp(-self.log_vars[0])
        loss_1 = precision_data * loss_data + 0.5 * self.log_vars[0]

        precision_phys = torch.exp(-self.log_vars[1])
        loss_2 = precision_phys * loss_phys + 0.5 * self.log_vars[1]

        return loss_1 + loss_2