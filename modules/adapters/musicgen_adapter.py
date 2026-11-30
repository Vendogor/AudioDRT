from transformers import MusicGenProcessor, MusicGenForConditionalGeneration
import torch

class MusicGenAdapter:
    def __init__(self, model_name: str = "facebook/musicgen-small"):
        self.processor = MusicGenProcessor.from_pretrained(model_name)
        self.model     = MusicGenForConditionalGeneration.from_pretrained(model_name).eval()

    def generate(
        self,
        prompt: str,
        duration_secs: float = 5.0,
        sampling_rate: int = 44100
    ) -> torch.Tensor:
        inputs = self.processor(text=prompt, return_tensors="pt")
        max_length = int(duration_secs * 100)  # approx frame count
        generated = self.model.generate(**inputs, max_length=max_length)
        audio = self.processor.decode(generated, sampling_rate=sampling_rate)
        # переводим numpy -> torch
        return torch.from_numpy(audio)
