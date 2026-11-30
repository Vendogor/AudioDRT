import torch

def selective_restoration(frames, mags, text_cond, diffusion, weights):
    """
    frames: [C, B, N] — time-domain frames
    mags:   [B, F, T] — magnitude maps per frame
    weights:[B]       — реставрационные веса
    returns restored_frames: [C, B, N]
    """
    C, B, N = frames.shape
    restored = torch.zeros_like(frames)
    # для каждого канала и батча
    for c in range(C):
        # комбинируем STFT mag+features в карту x
        x_map = mags[c]              # [B, F, T]
        # DIFFUSE
        r_map = diffusion.restore(x_map.unsqueeze(1), text_cond, steps=50).squeeze(1)
        # смешиваем в спектре
        Y = (1-weights.unsqueeze(-1).unsqueeze(-1))*x_map + \
             weights.unsqueeze(-1).unsqueeze(-1)*r_map
        # ISTFT
        for i in range(B):
            restored[c,i] = torch.istft(
                Y[i], n_fft=(x_map.size(1)-1)*2,
                hop_length=N, win_length=N
            )
    return restored
