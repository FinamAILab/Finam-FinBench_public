# SPDX-License-Identifier: Apache-2.0
# Portions derived from lmarena/arena-hard-auto (Apache-2.0).
# Copyright (c) 2025 FinamAILab
# NOTE: Modified by FinamAILab on 2025-12-11: refactored API client, fixed retries, added docstrings.

import torch
import os

import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import multiprocessing as mp

from tqdm import tqdm
from dataclasses import dataclass
from functools import partial
from typing import Dict, Callable, Optional

# Registries for loss functions and model classes
REGISTER_LOSSES: Dict[str, Callable] = {}
REGISTER_MODELS: Dict[str, Callable] = {}


def register_loss(name: str):
    """Decorator to register a loss function by name."""
    def decorator(func: Callable):
        REGISTER_LOSSES[name] = func
        return func
    return decorator


def register_model(name: str):
    """Decorator to register a model class by name."""
    def decorator(func: Callable):
        REGISTER_MODELS[name] = func
        return func
    return decorator


@dataclass
class ModelParams:
    coefs: torch.FloatTensor = None
    eta: Optional[torch.FloatTensor] = None


@register_model("bt")
class BTModel(nn.Module):
    """
    Bradley-Terry style model: maintains per-component logits.
    """
    def __init__(self, num_components):
        super().__init__()
        self.logits = nn.Parameter(
            nn.init.constant_(torch.empty(num_components), 0.5)
        )

    def forward(self):
        return self.logits, None


@register_model("rk")
class RKModel(nn.Module):
    """
    Rao-Kupper extension with a tie parameter (eta).
    """
    def __init__(self, num_components):
        super().__init__()
        self.logits = nn.Parameter(
            nn.init.constant_(torch.empty(num_components), 0.5)
        )
        self.eta = nn.Parameter(torch.tensor(0.1))

    def forward(self):
        return self.logits, self.eta
    

@register_loss("bt")
def bt_loss(
    logits: torch.Tensor,
    outcomes: torch.Tensor,
    alpha: float = 0.5,
    **kwargs,
):
    """
    Binary cross-entropy with logits for BT comparisons (stable variant).
    """
    loss = F.binary_cross_entropy_with_logits(
        logits,
        outcomes.float(),
        reduction='sum'
    )
    return loss
    

@register_loss("rk")
def rk_loss(
    logits: torch.Tensor,
    outcomes: torch.Tensor,
    eta: torch.Tensor,
    alpha: float = 0.5,
    eps: float = 1e-10,
    **kwargs,
):
    """
    Rao-Kupper loss with tie handling.
    outcomes: 1=win, 0=loss, 0.5=tie
    """
    logits = torch.where(outcomes == 0, -logits, logits)

    probs_w = torch.sigmoid(logits - eta)
    probs_l = torch.sigmoid(-1 * logits - eta)
    probs_t = 1 - probs_w - probs_l

    # ties encoded as 0.5
    ties = (outcomes == 0.5).long()

    A = torch.stack((probs_w, probs_t))
    p = A.take_along_dim(dim=0, indices=ties.unsqueeze(0))

    loss = -torch.log(p + eps).mean()
    return loss


def fit_pairwise_model(
    features: torch.Tensor, 
    outcomes: torch.Tensor,
    loss_type: str = 'bt', 
    indices: torch.Tensor = None,
    lr: float = 0.1, 
    tol: float = 1e-9, 
    max_epochs: int = 50
):
    """
    Fit a pairwise comparison model (BT or RK) using LBFGS.
    features: [N, K] one-hot comparisons
    outcomes: [N] labels (1/0 or 0.5 for ties)
    """
    model_cls = REGISTER_MODELS[loss_type]
    loss_func = REGISTER_LOSSES[loss_type]
    
    if indices is not None:
        features = features[indices]
        outcomes = outcomes[indices]
        
    assert not features.isnan().any()
    
    model = model_cls(num_components=features.shape[1])

    optimizer = optim.LBFGS(
        model.parameters(),
        lr=lr,
        max_iter=max_epochs,
        tolerance_grad=tol,
        tolerance_change=tol,
    )

    def closure():
        optimizer.zero_grad()
        logits, eta = model()
        _logits = features @ logits
        loss = loss_func(logits=_logits, outcomes=outcomes, eta=eta)
        loss.backward()
        return loss

    optimizer.step(closure)

    logits, eta = model()
    return logits.detach(), eta if eta is None else eta.detach()


def worker_fn_pairwise_model(features, outcomes, loss_type, boot_idxs, idx):
    indices = boot_idxs[idx]
    return fit_pairwise_model(features, outcomes, loss_type, indices)


def bootstrap_pairwise_model(
    features: torch.Tensor,
    outcomes: torch.Tensor,
    loss_type: str = "bt",
    num_round: int = 100,
):
    """
    Bootstrap training of pairwise models for uncertainty estimates.
    """
    boot_idxs = np.random.randint(
        low=0, high=features.shape[0], 
        size=(num_round, features.shape[0])
    )
    
    results = [fit_pairwise_model(features, outcomes, loss_type, boot_idxs[i]) for i in tqdm(range(num_round))]
        
    logit_stacks = torch.stack([result[0] for result in results])
    
    if results[0][1] is not None:
        eta_stacks = torch.stack([result[1] for result in results])
    else:
        eta_stacks = None
    
    return logit_stacks, eta_stacks


def fit_binary_model(
    features: np.ndarray,
    outcomes: np.ndarray,
    indices: np.ndarray = None,
    max_iter: int = 1000,
):
    """
    Fit a binary logistic regression model using scikit-learn.
    """
    from sklearn.linear_model import LogisticRegression
    
    if indices is not None:
        features = features[indices]
        outcomes = outcomes[indices]
    
    model = LogisticRegression(max_iter=max_iter)
    model.fit(features, outcomes)
    
    return model.coef_, model.intercept_


def worker_fn_binary_model(idx, features, outcomes, boot_idxs):
    indices = boot_idxs[idx]
    return fit_binary_model(features, outcomes, indices)


def bootstrap_binary_model(
    features: np.ndarray,
    outcomes: np.ndarray,
    num_round: int = 100,
    num_cpu: Optional[int] = None,
):
    """
    Bootstrap a binary model in parallel using multiprocessing Pool.
    """
    boot_idxs = np.random.randint(
        low=0, high=features.shape[0], 
        size=(num_round, features.shape[0])
    )
    
    try:
        mp.set_start_method('spawn')
    except RuntimeError:
        pass
    
    worker = partial(
        worker_fn_binary_model,
        features,
        outcomes, 
        boot_idxs
    )
    
    num_cpu = num_cpu if num_cpu else os.cpu_count() // 4
    print(f"INFO: Using {num_cpu} CPUs for bootstrapping.")
    
    with mp.Pool(num_cpu) as pool:
        results = list(
            tqdm(pool.imap(worker, range(num_round)), total=num_round)
        )

    coef_stacks = [result[0] for result in results]
    intercept_stacks = [result[1] for result in results]
    
    return coef_stacks, intercept_stacks


def one_hot_encode(items, baseline="o3-mini-2025-01-31"):
    """
    One-hot encode a list of items with a special baseline column set to -1 (contrast coding).
    Returns (tensor, unique_item_list).
    """
    unique_items = sorted(set(items + [baseline]))
    item_to_index = {item: idx for idx, item in enumerate(unique_items)}

    one_hot_matrix = []
    for item in items:
        vec = [0] * len(unique_items)
        vec[item_to_index[item]] = 1
        vec[item_to_index[baseline]] = -1
        one_hot_matrix.append(vec)

    return torch.tensor(one_hot_matrix, dtype=torch.float32), unique_items


def to_winrate_probabilities(
    coefs,
    models,
    baseline_model="o3-mini-2025-01-31",
):
    """
    Convert Bradley-Terry coefficients into win probabilities vs a baseline.
    """
    baseline_idx = models.index(baseline_model)
    
    exp_coefs = torch.exp(coefs)
    probs = torch.zeros(coefs.shape[0], coefs.shape[1])
    
    for idx in range(len(models)):
        if models[idx] == baseline_model:
            probs[:, idx] = 0.5
        probs[:, idx] = exp_coefs[:, idx] / (exp_coefs[:, idx] + exp_coefs[:, baseline_idx])
        
    return probs
