import torch
import torchaudio
from pytorch_wavelets import DWT1D, DWTInverse1D
from kymatio.torch import Scattering1D
# import pywt


def stft_mag_phase(
    x: torch.Tensor,
    n_fft: int = 2048,
    hop_length: int = 512
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute STFT magnitude & phase.
    Accepts 1D (T,) or batched (B, T) time-series.
    Returns:
      mag: (B, F, T_frames)
      phase: (B, F, T_frames)
    """
    # ensure batched
    if x.dim() == 1:
        x = x.unsqueeze(0)         # (1, T)
    X = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        return_complex=True
    )
    return X.abs(), X.angle()


def dwt_channels(
    x: torch.Tensor,
    wavelets: tuple[str, ...] = ("db4", "sym5")
) -> torch.Tensor:
    """
    One‐level DWT for each wavelet in `wavelets`.
    Input: (B, T) or (T,) Tensor on CPU or GPU.
    Output: (B, 2 * len(wavelets), L)
    where L ≈ ceil(T/2).
    """
    # flatten batch & move to CPU for pywt
    is_batched = x.dim() == 2
    x_cpu = x.detach().cpu() if x.device.type != "cpu" else x.detach()
    arr = x_cpu.numpy() if is_batched else x_cpu.squeeze(0).numpy()

    channels = []
    for w in wavelets:
        cA, cD = pywt.dwt(arr, w)
        # back to torch, keep same dtype
        tA = torch.as_tensor(cA, dtype=x.dtype)
        tD = torch.as_tensor(cD, dtype=x.dtype)
        channels.append(tA)
        channels.append(tD)

    stacked = torch.stack(channels, dim=1)  # (B, C, L)
    # restore device
    return stacked.to(x.device)


def scattering_channels(
    x: torch.Tensor,
    J: int = 6,
    Q: int = 8,
    backend: str = "torch_skcuda",
    # backend: str = "torch",
) -> torch.Tensor:
    """
    1D scattering transform via Kymatio.
    Input: (B, T) or (T,) Tensor.
    Output: (B, C_scat, L_scat) Tensor on same device.
    """
    if x.dim() == 1:
        x = x.unsqueeze(0)

    device = x.device
    scattering = Scattering1D(
        J=J,
        Q=Q,
        shape=x.shape[-1],
        backend=backend
    ).to(device)

    return scattering(x)


def extract_all_features(
    x: torch.Tensor,
    wavelets: tuple[str, ...] = ("db4", "sym5"),
    J: int = 6,
    Q: int = 8,
    n_fft: int = 2048,
    hop_length: int = 512
) -> torch.Tensor:
    """
    Combine STFT mag, STFT phase, DWT channels, and scattering into one tensor.
    Returns shape: (B, F_total, T_frames)
    """
    mag, phase = stft_mag_phase(x, n_fft, hop_length)
    # bring mag/phase into “channel” dim
    mag = mag.unsqueeze(1)       # (B, 1, F, T)
    phase = phase.unsqueeze(1)   # (B, 1, F, T)

    # reshape to (B, C, T) for DWT & scattering if needed
    # assume x was (B, T)
    dwt = dwt_channels(x, wavelets)     # (B, C_dwt, L_dwt)
    scat = scattering_channels(x, J, Q) # (B, C_scat, L_scat)

    # you may need to align time dims (pad/resample) before concat
    features = torch.cat(
        [mag.flatten(2), phase.flatten(2), dwt, scat],
        dim=1
    )
    return features


class WaveletFeatures:
    def __init__(self, wave='db4', level=4, mode='symmetric'):
        """
        wave – тип вейвлета, level – число уровней.
        mode – граничное условие: 'symmetric', 'zero', 'periodic'.
        """
        self.dwt = DWT1D(
            J=level, 
            wave=wave, 
            mode=mode, 
            transform='dwt'      # 'dwt' или 'swt' для непрерывного
        )
        self.idwt = DWTInverse1D(
            J=level, 
            wave=wave, 
            mode=mode
        )

    def forward(self, x: torch.Tensor):
        """
        x: [B, C, T] – батч одно- или многоканального сигнала
        Возвращает:
          - coeffs: list с коэффициентами [approx, (detail_lvl1, …, detail_lvlJ)]
        """
        Yl, Yh = self.dwt(x)
        # Yl: [B, C, T/(2^J)] – аппроксимация
        # Yh: list из J тензоров детализации
        return Yl, Yh

    def inverse(self, Yl, Yh):
        """Обратное преобразование."""
        x_recon = self.idwt([Yl, Yh])
        return x_recon
