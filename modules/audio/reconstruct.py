# Fragments, Bands and Channel Mixing Bus

from src.audio_diffusion_pipeline.framing import overlap_add

def merge_channels(wav, mode="stereo"):
    # inverse of split_channels
    if mode == "mono":
        return wav.mean(0, keepdim=True)
    if mode == "mid_side":
        M, S = wav
        L = M + S; R = M - S
        return torch.stack([L,R], dim=0)
    return wav

def reconstruct_pipeline(frames, H, length, mode):
    wav = overlap_add(frames, H, length)  # [C, T]
    return merge_channels(wav, mode)
