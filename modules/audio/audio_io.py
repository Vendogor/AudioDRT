import torchaudio
import soundfile as sf

def load_audio(path: str, sr: int = 88200):         # 88200, 44100, 16000
    wav, orig_sr = torchaudio.load(path)            # [C, T]
    if orig_sr != sr:
        wav = torchaudio.transforms.Resample(orig_sr, sr)(wav)
    return wav, sr

def save_audio(wav, sr: int, path: str):
    """
    wav: Tensor[C, T], сохраняем транспонировав на [T, C]
    """
    data = wav.cpu().numpy().T
    sf.write(path, data, sr)
