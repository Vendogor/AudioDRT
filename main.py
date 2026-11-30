# main.py
import argparse
import torch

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

from modules.logging.logger import setup_logger
# logger = setup_logger("main", clearml=True)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input",    required=True)
    p.add_argument("--output",   required=True)
    p.add_argument("--channels", choices=["mono","stereo","mid_side"], default="stereo")
    p.add_argument("--prompt",   type=str, default=None)
    p.add_argument("--N",        type=int, default=4096)
    p.add_argument("--H",        type=int, default=1024)
    p.add_argument("--q_thr",    type=float, default=0.2)
    p.add_argument("--project",  type=str, default="AudioDiffusionRestoration")
    p.add_argument("--task",     type=str, default="restore_run")
    return p.parse_args()

def main():
    args = parse_args()

    # 1. Init ClearML
    task = init_task(args.project, args.task)
    log_hparams(task, vars(args))

    # 2. Load & split
    wav, sr = load_audio(args.input, sr=88200)
    wav = split_channels(wav, args.channels)           # [C, T]
    log_metrics(0, {"sr": sr, "channels": wav.size(0)})

    # 3. Frame
    frames = frame_signal(wav, args.N, args.H)         # [C, B, N]
    C, B, N = frames.shape
    log_metrics(0, {"num_frames": B})

    # 4. Features & weights
    # (для краткости пропущен полный код извлечения)
    mags = torch.zeros(B, C)   # placeholder
    weights = compute_weights(mags.flatten(0,1), Q_thr=args.q_thr)
    log_metrics(0, {"mean_weight": float(weights.mean())})

    # 5. Diffusion + Text Adapter
    diffusion = DiffusionGenerator("your-org/spectro-diffusion")
    text_cond = CLIPAdapter()(args.prompt) if args.prompt else None

    # 6. Selective restoration (логгируем weight для каждого кадра)
    restored_frames = selective_restoration(
        frames, mags, text_cond, diffusion, weights
    )
    for i, w in enumerate(weights):
        log_metrics(i+1, {"frame_weight": float(w)})

    # 7. Reconstruct & save
    out = reconstruct_pipeline(restored_frames, args.H, wav.size(1), args.channels)
    save_audio(out, sr, args.output)
    upload_artifact("restored_audio", args.output)

    print("Done. Restored audio saved to", args.output)

if __name__ == "__main__":
    main()



# logger = setup_logger("main", clearml=True)

# def main():
#     logger.info("Запуск main")
#     orch = Orchestrator("configs/pipeline.yaml")
#     orch.run()
#     logger.info("Пайплайн завершён успешно")
