import flax.linen as nn
from typing import Tuple

from .encoder import SlotAttentionBackbone
from .slot_attention import SlotAttentionMechanism
from .decoder import Decoder

class SlotAttentionAutoEncoder(nn.Module):
    resolution: Tuple[int, int] = (64, 64)
    num_slots: int = 4
    iters: int = 3
    hidden_dim: int = 64

    def setup(self):
        self.encoder = SlotAttentionBackbone(self.resolution, self.hidden_dim)
        self.slot_attn = SlotAttentionMechanism(self.num_slots, self.iters, self.hidden_dim)
        self.decoder = Decoder(self.resolution, (8, 8), self.hidden_dim)

    def __call__(self, x):
        features = self.encoder(x) # [B, N, D]

        slots = self.slot_attn(features) # [B, K, D]

        recon, masks, slot_images = self.decoder(slots)

        return recon, masks, slot_images
