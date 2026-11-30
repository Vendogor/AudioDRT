from modules.audio.audio_io import load_audio, save_audio
from modules.audio.channels import split_channels
from modules.audio.framing import frame_signal, overlap_add

from modules.features.features import stft_mag_phase, dwt_channels, scattering_channels
from modules.features.quality import spectral_flatness, compute_weights

from modules.adapters.clip_adapter import CLIPAdapter
from modules.adapters.clap_adapter import CLAPAdapter
from modules.adapters.musicgen_adapter import MusicGenAdapter

from modules.diffusion.diffusion import DiffusionGenerator
from modules.diffusion.restoration import selective_restoration

from modules.audio.reconstruct import reconstruct_pipeline

from utils.clearml import init_task, log_hparams, log_metrics, upload_artifact
from src.pipeline.orchestrator import Orchestrator



def run_pipeline(...):
    # примерный псевдокод:
    task = init_task(...)
    x, sr = load_audio(...)
    x = split_channels(x, mode)
    frames = frame_signal(x, N, H)
    mags, feats = extract_features(frames)
    weights = compute_weights(mags)

    # TODO: Куда эту часть?
    # text_emb_clip = clip.encode_text(prompt_clip)
    # text_emb_clap = clap.encode_text(prompt_clap)
    # restored = diffusion.restore(frames, text_cond=[text_emb_clip, text_emb_clap])

    restored = selective_restoration(frames, feats, weights, text_cond, diffusion_model)
    
    output = overlap_add(restored, H, length)
    save_audio(output, sr, path)
    upload_artifact(...)
