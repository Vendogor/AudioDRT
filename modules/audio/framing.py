import torch

def frame_signal(wav: torch.Tensor, N: int, H: int) -> torch.Tensor:
    """
    wav: [C, T] → frames: [C, F_count, N]
    """
    return wav.unfold(1, N, H)

def overlap_add(frames: torch.Tensor, H: int, length: int) -> torch.Tensor:
    """
    frames: [C, F_count, N] → wav: [C, length]
    """
    C, F, N = frames.shape
    out = torch.zeros(C, (F-1)*H + N, device=frames.device)
    for i in range(F):
        out[:, i*H : i*H+N] += frames[:, i]
    return out[:, :length]
