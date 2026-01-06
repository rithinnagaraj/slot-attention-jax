import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
from typing import Tuple

from .encoder import build_grid

class Decoder(nn.Module):
  resolution: Tuple[int, int] = (64, 64)
  resolution_bb: Tuple[int, int] = (8, 8)
  hidden_dim: int = 64

  def setup(self):
    self.pos_grid = nn.Dense(self.hidden_dim, use_bias=False)

    self.conv1 = nn.ConvTranspose(self.hidden_dim, kernel_size=(5, 5), strides=(2, 2), padding='SAME')
    self.conv2 = nn.ConvTranspose(self.hidden_dim, kernel_size=(5, 5), strides=(2, 2), padding='SAME')
    self.conv3 = nn.ConvTranspose(self.hidden_dim, kernel_size=(5, 5), strides=(2, 2), padding='SAME')

    self.conv4 = nn.ConvTranspose(4, kernel_size=(5, 5), strides=(1, 1), padding='SAME')

    self.grid = self.variable('constants', 'grid_dec', build_grid, self.resolution_bb).value # [h_init, w_init, 4]

  def __call__(self, slots):
    b, k, d = slots.shape # [B, K, D]
    h_init, w_init = self.resolution_bb

    x = slots.reshape(b*k, d)

    x = jnp.tile(x[:, None, None, :], (1, h_init, w_init, 1)) # [B*K, h_init, w_init, D]

    embed = self.pos_grid(self.grid) # [h_init, w_init, D]
    x = x + embed

    x = self.conv1(x)
    x = nn.relu(x)
    x = self.conv2(x)
    x = nn.relu(x)
    x = self.conv3(x)
    x = nn.relu(x)
    x = self.conv4(x) # [B*K, h_out, w_out, 4]

    h_out, w_out = self.resolution
    x = x.reshape(b, k, h_out, w_out, 4)

    dec_img = x[:, :, :, :, :3]
    dec_mask = x[:, :, :, :, 3:4]

    dec_mask = nn.softmax(dec_mask, axis=1)
    dec_img = nn.sigmoid(dec_img)

    # [B, H_out, W_out, 3]
    reconstruction = jnp.sum(dec_img * dec_mask, axis=1) #applying the mask and summation

    return reconstruction, dec_mask, dec_img
