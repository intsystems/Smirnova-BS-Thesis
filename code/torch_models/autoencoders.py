import torch
from torch import nn

class AutoEncoder(nn.Module):
    def __init__(self,
                 encoder: torch.nn.Module,
                 decoder: torch.nn.Module,
                 device: torch.device = torch.device('cpu')):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def encode(self, input: torch.Tensor):
        assert input.device == self.device
        return self.encoder(input)

    def decode(self, latent: torch.Tensor):
        assert latent.device == self.device
        return self.decoder(latent)

    def get_latent(self, input):
        return self.encode(input)

    def forward(self, input):
        return self.decode(self.get_latent(input))

