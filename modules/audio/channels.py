import torch

# TODO: узнать пошагово что делает код
def split_channels(wav: torch.Tensor, mode: str = "stereo") -> torch.Tensor:
    """
    mode: "mono", "stereo", "mid_side"
    returns Tensor[C, T]
    """
    if mode == "mono":
        return wav.mean(dim=0, keepdim=True)
    if mode == "mid_side" and wav.size(0) == 2:
        L, R = wav
        M = 0.5 * (L + R)
        S = 0.5 * (L - R)
        return torch.stack([M, S], dim=0)
    return wav  # stereo
