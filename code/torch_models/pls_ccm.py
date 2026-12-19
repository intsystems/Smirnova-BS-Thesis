import torch
import torch.nn.functional as F

from torch_models.autoencoders import AutoEncoder
from torch_models.pls_ae import PLS_AE
from torch_models.ccm_metrics import CanonicalCCM


class PLS_CCM(PLS_AE):
    def __init__(self,
                 x_autoenc: AutoEncoder,
                 y_autoenc: AutoEncoder,
                 source: torch.Tensor,
                 target: torch.Tensor,
                 ccm_measure: CanonicalCCM):
        super().__init__(x_autoenc, y_autoenc)

        self.ccm_measure = ccm_measure
        with torch.no_grad():
            self.ccm_train = ccm_measure(source.to(self.device),
                                         target.to(self.device)).detach()

    def calc_ccm_loss(self, x_batch: torch.Tensor, y_batch: torch.Tensor):
        """Compare the full training fragment with its fixed reference."""
        x_latent, y_latent = self.get_latent(x_batch, y_batch)
        latent_ccm = self.ccm_measure(x_latent, y_latent)
        return F.mse_loss(latent_ccm, self.ccm_train.to(latent_ccm))
