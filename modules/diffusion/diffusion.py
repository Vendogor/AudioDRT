import torch
from diffusers import DDPMScheduler, UNet2DConditionModel

class DiffusionGenerator:
    def __init__(self, model_name: str, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # U-Net with conditioning (C channels + text cond)
        self.unet = UNet2DConditionModel.from_pretrained(model_name).to(self.device)
        self.scheduler = DDPMScheduler.from_pretrained(model_name)

    @torch.no_grad()
    def restore(self, x, text_cond=None, steps=50):
        """
        x: [B, C, H, W] — спектро-вейвлет-карты
        text_cond: [B, D] или None
        """
        # if model supports cross-attention:
        out = self.unet(
            sample=x.to(self.device),
            timesteps=self.scheduler.timesteps[:steps],
            encoder_hidden_states=text_cond.to(self.device) if text_cond is not None else None
        ).sample
        return out
