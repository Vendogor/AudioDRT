import torch

def spectral_flatness(mag: torch.Tensor, eps=1e-8) -> torch.Tensor:
    """
    mag: [F], возвращает Q ∈ (0,1]
    """
    geo = torch.exp(torch.log(mag+eps).mean())
    arith = mag.mean()
    return geo / (arith + eps)

def compute_weights(mags, Q_thr=0.2):
    """
    mags: Tensor[F] или [B, F]
    возвращает w: [B] в [0,1]
    """
    Q = spectral_flatness(mags)
    w = ((Q - Q_thr)/(1-Q_thr)).clamp(0,1)
    return w
