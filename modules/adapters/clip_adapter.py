import torch.nn as nn
from transformers import CLIPTextModel, CLIPTokenizer

class CLIPAdapter(nn.Module):
    def __init__(self, clip_model="openai/clip-vit-base-patch32", proj_dim=512):
        super().__init__()
        self.tokenizer = CLIPTokenizer.from_pretrained(clip_model)
        self.clip = CLIPTextModel.from_pretrained(clip_model)
        self.proj = nn.Linear(self.clip.config.hidden_size, proj_dim)

    def forward(self, prompt: str):
        toks = self.tokenizer(prompt, return_tensors="pt", padding=True)
        h = self.clip(**toks).last_hidden_state.mean(1)  # [1, H]
        return self.proj(h)                              # [1, proj_dim]
