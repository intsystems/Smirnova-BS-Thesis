"""Reuse the original autoencoders/losses; select epochs by validation forecast MSE."""
import copy
import random
import numpy as np
import torch
from torch import nn
from sklearn.cross_decomposition import CCA, PLSCanonical

from torch_models.autoencoders import AutoEncoder
from torch_models.pls_ae import PLS_AE
from torch_models.pls_ccm import PLS_CCM
from torch_models.ccm_metrics import CanonicalCCM
from experiment.forecast import smap


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def make_autoencoder(dimension, k, device, hidden_width=None):
    width = k if hidden_width is None else hidden_width
    if type(width) is not int or width < 1:
        raise ValueError("hidden_width must be a positive integer")
    def network(a, b, c, d):
        return nn.Sequential(nn.Linear(a, b), nn.LeakyReLU(), nn.Linear(b, c),
                             nn.LeakyReLU(), nn.Linear(c, d))
    return AutoEncoder(network(dimension, width, width, k),
                       network(k, width, width, dimension), device=device).to(device)


def neural_representations(model, x, y):
    model.eval()
    with torch.no_grad():
        tx = torch.as_tensor(x, dtype=torch.float32, device=model.device)
        ty = torch.as_tensor(y, dtype=torch.float32, device=model.device)
        t, u = model.get_latent(tx, ty)
    return t.cpu().numpy(), u.cpu().numpy()


def neural_decode(model, u):
    with torch.no_grad():
        return model.decode(
            y_latent=torch.as_tensor(u, dtype=torch.float32, device=model.device)
            ).cpu().numpy()


def fit_neural(x, y, split, k, seed, lambda_cm, config, device, output):
    set_seed(seed)
    train = split["train"]
    val_rows = split["val"] + 1
    tx = torch.as_tensor(x[train], dtype=torch.float32, device=device)
    ty = torch.as_tensor(y[train], dtype=torch.float32, device=device)
    width = config.get("hidden_width", k)
    xe = make_autoencoder(x.shape[1], k, device, hidden_width=width)
    ye = make_autoencoder(6, k, device, hidden_width=width)
    if lambda_cm > 0:
        model = PLS_CCM(xe, ye, tx, ty, CanonicalCCM(config["eta"]))
    else:
        model = PLS_AE(xe, ye)
    parameters = list(xe.parameters()) + list(ye.parameters())
    optimizer = torch.optim.Adam(parameters, lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config["lr_step"], gamma=config["lr_gamma"])
    best, best_state, history = None, None, []
    batch_size = config["batch_size"] or len(train)
    if batch_size < 2:
        raise ValueError("Covariance loss requires batch_size >= 2")
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        batches = list(torch.arange(len(train), device=device).split(batch_size))
        if len(batches[-1]) == 1 and len(batches) > 1:
            batches[-2] = torch.cat([batches[-2], batches[-1]])
            batches.pop()
        sums = np.zeros(3)
        for ix in batches:
            optimizer.zero_grad(set_to_none=True)
            t, u = model.get_latent(tx[ix], ty[ix])
            rx, ry = model.decode(t, u)
            lx = model.calc_recovering_loss(tx[ix], rx)
            ly = model.calc_recovering_loss(ty[ix], ry)
            lc = model.calc_consistency_loss(t, u)
            loss = config["lambda_x"] * lx + config["lambda_y"] * ly + config["lambda_cov"] * lc
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite PLS-AE loss")
            loss.backward()
            optimizer.step()
            sums += np.array([lx.item(), ly.item(), lc.item()]) * len(ix) / len(train)
        cm = 0.0
        if lambda_cm > 0:
            # The CCM penalty uses the full training sequence in a separate update.
            optimizer.zero_grad(set_to_none=True)
            penalty = model.calc_ccm_loss(tx, ty)
            if not torch.isfinite(penalty):
                raise FloatingPointError("Non-finite C_eta loss")
            (lambda_cm * penalty).backward()
            optimizer.step()
            cm = penalty.item()
        scheduler.step()
        row = {"epoch": epoch, "loss_x": sums[0], "loss_y": sums[1],
               "loss_cov": sums[2], "loss_cm": cm}
        if epoch == 1 or epoch % config["eval_every"] == 0 or epoch == config["epochs"]:
            t, u = neural_representations(model, x, y)
            candidates = []
            for theta in config["theta_grid"]:
                pred, _ = smap(t, u, split["library"], split["val"], theta)
                score = float(np.mean((neural_decode(model, pred) - y[val_rows]) ** 2))
                if not np.isfinite(score):
                    raise FloatingPointError("Non-finite validation forecast")
                candidates.append((score, theta))
            score, theta = min(candidates)
            row.update(validation_mse_standardized=score, theta=theta)
            if best is None or score < best["validation_mse_standardized"]:
                best = {"validation_mse_standardized": score, "theta": theta, "epoch": epoch,
                        "k": k, "seed": seed, "lambda_cm": lambda_cm}
                best_state = {"x": copy.deepcopy(xe.state_dict()), "y": copy.deepcopy(ye.state_dict())}
        history.append(row)
    xe.load_state_dict(best_state["x"])
    ye.load_state_dict(best_state["y"])
    model.eval()
    torch.save({"x": {k: v.cpu() for k, v in best_state["x"].items()},
                "y": {k: v.cpu() for k, v in best_state["y"].items()},
                "selection": best, "input_dimension": x.shape[1],
                "hidden_width": width}, output / "checkpoint.pt")
    return model, best, history


class LinearPair:
    def __init__(self, method, k):
        self.method = method
        if method not in {"pls", "cca"}:
            raise ValueError(f"Unknown linear method: {method}")
        if method == "pls":
            self.model = PLSCanonical(n_components=k, scale=False) 
        else:
            self.model = CCA(n_components=k, scale=False, max_iter=2000)

    def fit(self, x, y):
        self.model.fit(x, y)
        return self

    def transform(self, x, y):
        return self.model.transform(x, y)

    def decode(self, u):
        return self.model.inverse_transform(np.zeros_like(u), u)[1]
