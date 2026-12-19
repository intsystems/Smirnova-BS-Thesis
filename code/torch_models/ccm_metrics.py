"""The manuscript's C_eta: one query, soft neighbours, coordinate correlation."""
import math

import torch
import torch.nn.functional as F


class CanonicalCCM:
    def __init__(self, eta: float = 1.0):
        if not math.isfinite(eta) or eta <= 0:
            raise ValueError("eta must be finite and positive")
        self.eta = eta

    @staticmethod
    def pearson_corr_coef(x_arr: torch.Tensor, y_arr: torch.Tensor):
        if x_arr.shape != y_arr.shape or x_arr.ndim != 1:
            raise ValueError("Coordinate correlation requires two equal-sized vectors")
        x_centered = x_arr - x_arr.mean()
        y_centered = y_arr - y_arr.mean()
        cov = torch.dot(x_centered, y_centered)
        x_std = torch.sqrt(torch.dot(x_centered, x_centered))
        y_std = torch.sqrt(torch.dot(y_centered, y_centered))
        # Zero covariance alone must not suppress the correlation gradient.
        if x_std.detach().item() == 0 or y_std.detach().item() == 0:
            return cov * 0.0
        return cov / (x_std * y_std)

    def __call__(self, x_elems: torch.Tensor, y_elems: torch.Tensor):
        if (x_elems.ndim != 2 or y_elems.ndim != 2
                or len(x_elems) != len(y_elems) or len(x_elems) < 2
                or y_elems.shape[1] < 3):
            raise ValueError("C_eta requires paired matrices, n >= 2 and target dimension >= 3")
        # Use the last row as the query and all earlier rows as its library.
        distances = torch.cdist(x_elems[:-1], x_elems[-1:], p=2).squeeze(1)
        weights = F.softmax(-distances / self.eta, dim=0)
        reconstructed = (y_elems[:-1] * weights[:, None]).sum(dim=0)
        return self.pearson_corr_coef(reconstructed, y_elems[-1])
