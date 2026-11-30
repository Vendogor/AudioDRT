from transformers import ClapProcessor, ClapForAudioTextRetrieval
import torch

class CLAPAdapter:
    def __init__(self, model_name: str = "laion/clap-htsat-unfused"):
        self.processor = ClapProcessor.from_pretrained(model_name)
        self.model     = ClapForAudioTextRetrieval.from_pretrained(model_name).eval()

    def encode_text(self, prompt: str) -> torch.Tensor:
        inputs = self.processor(text=[prompt], return_tensors="pt", padding=True)
        with torch.no_grad():
            text_emb = self.model.get_text_features(**inputs)
        return text_emb  # shape: [1, D]

    def encode_audio(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        inputs = self.processor(wav=wav, sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            audio_emb = self.model.get_audio_features(**inputs)
        return audio_emb  # shape: [1, D]
