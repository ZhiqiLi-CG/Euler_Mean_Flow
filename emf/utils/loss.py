import torch


def stopgrad(x):
    return x.detach()


def adaptive_l2_loss(error, gamma=0.5, c=1e-3, beta=None, reduce="mean"):
    """
    Adaptive L2 loss: sg(w) * ||Δ||_2^2, where w = 1 / (||Δ||^2 + c)^p, p = 1 - γ
    Args:
        error: Tensor of shape (B, C, W, H)
        gamma: Power used in original ||Δ||^{2γ} loss
        c: Small constant for stability
        beta: optional per-sample weight
        reduce: "mean" (CelebA-HQ experiments) or "sum" (ImageNet experiment)
            over the non-batch dimensions when forming ||Δ||^2
    Returns:
        Scalar loss
    """
    if reduce == "mean":
        delta_sq = torch.mean(error ** 2, dim=tuple(range(1, error.ndim)), keepdim=False)
    elif reduce == "sum":
        delta_sq = torch.sum(error ** 2, dim=tuple(range(1, error.ndim)), keepdim=False)
    else:
        raise ValueError(reduce)
    p = 1.0 - gamma
    w = 1.0 / (delta_sq + c).pow(p)
    if beta is not None:
        loss = beta*delta_sq
    else:
        loss = delta_sq  # ||Δ||^2
    return (stopgrad(w) * loss).mean()


def adaptive_l2_loss_square(error, gamma=0.5, c=1e-3, beta=None):
    """
    Same as adaptive_l2_loss, but `error` already holds squared residuals
    (used by the auxiliary-branch model, which mixes two squared terms).
    """
    delta_sq = torch.mean(error, dim=tuple(range(1, error.ndim)), keepdim=False)
    p = 1.0 - gamma
    w = 1.0 / (delta_sq + c).pow(p)
    if beta is not None:
        loss = beta*delta_sq
    else:
        loss = delta_sq  # ||Δ||^2
    return (stopgrad(w) * loss).mean()
