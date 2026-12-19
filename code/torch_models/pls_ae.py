import math
import torch
import torch.nn.functional as F

from typing import Optional
from torch_models.autoencoders import AutoEncoder


def standard_norm_pdf(x: torch.Tensor) -> torch.Tensor:
    return 1 / (2 * math.pi)**0.5 * torch.exp(-0.5 * x**2)


class PLS_AE:
    def __init__(self,
                 x_autoenc: AutoEncoder,
                 y_autoenc: AutoEncoder):
        assert x_autoenc.device == y_autoenc.device

        self.x_autoenc = x_autoenc
        self.y_autoenc = y_autoenc
        self.device = x_autoenc.device

    def train(self):
        self.x_autoenc.train()
        self.y_autoenc.train()

    def eval(self):
        self.x_autoenc.eval()
        self.y_autoenc.eval()

    def _call_autoencoder_method(self,
                                 method_name: str,
                                 input: Optional[torch.Tensor] = None,
                                 target: Optional[torch.Tensor] = None):
        if not input is None and not target is None:
            assert input.shape[0] == target.shape[0]

        output = []
        x_method = getattr(self.x_autoenc, method_name)
        y_method = getattr(self.y_autoenc, method_name)

        if not input is None:
            output.append(x_method(input))

        if not target is None:
            output.append(y_method(target))

        if len(output) == 0:
            return None
        elif len(output) == 1:
            return output[0]
        else:
            return output[0], output[1]

    def encode(self,
               input: Optional[torch.Tensor] = None,
               target: Optional[torch.Tensor] = None):
        return self._call_autoencoder_method("encode", input, target)

    def get_latent(self,
                   input: Optional[torch.Tensor] = None,
                   target: Optional[torch.Tensor] = None):
        return self._call_autoencoder_method("get_latent", input, target)

    def decode(self,
               x_latent: Optional[torch.Tensor] = None,
               y_latent: Optional[torch.Tensor] = None):
        return self._call_autoencoder_method("decode", x_latent, y_latent)

    @staticmethod
    def calc_consistency_loss(x_latent: torch.Tensor, y_latent: torch.Tensor):
        assert x_latent.size() == y_latent.size()
        assert x_latent.ndim == 2

        k_objects, latent_dim = x_latent.shape
        x_latent_centered = x_latent - x_latent.mean(dim=0, keepdim=True)
        y_latent_centered = y_latent - y_latent.mean(dim=0, keepdim=True)

        cov_mat = x_latent_centered.T @ y_latent_centered
        features_cov = cov_mat.diag()
        trace = features_cov.sum()
        trace /= (latent_dim * k_objects**0.5)

        return standard_norm_pdf(trace)

    @staticmethod
    def calc_recovering_loss(input: torch.Tensor, recov_input: torch.Tensor):
        return F.mse_loss(input, recov_input, reduction='mean')

