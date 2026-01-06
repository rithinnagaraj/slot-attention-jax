import jax
import jax.numpy as jnp
import flax.linen as nn
import flax.linen.activation as nn_act
import numpy as np
from typing import Tuple

class Encoder(nn.Module):
  hidden_dim: int=64
  def setup(self):
    self.conv1 = nn.Conv(features=self.hidden_dim, kernel_size=(5, 5), padding='SAME')
    self.conv2 = nn.Conv(features=self.hidden_dim, kernel_size=(5, 5), padding='SAME')
    self.conv3 = nn.Conv(features=self.hidden_dim, kernel_size=(5, 5), padding='SAME')
    self.conv4 = nn.Conv(features=self.hidden_dim, kernel_size=(5, 5), padding='SAME')

  def __call__(self, x):
    x = self.conv1(x)
    x = nn_act.relu(x)
    x = self.conv2(x)
    x = nn_act.relu(x)
    x = self.conv3(x)
    x = nn_act.relu(x)
    x = self.conv4(x)

    return x

def build_grid(resolution):
    h, w = resolution
    ranges = [np.linspace(0., 1., num=res) for res in (h, w)]
    grid = np.meshgrid(*ranges, indexing='ij')
    grid = np.stack(grid, axis=-1) # [H, W, 2]

    grid = np.concatenate([grid, 1.0 - grid], axis=-1) # [H, W, 4]

    return jnp.array(grid, dtype=jnp.float32)[None, ...]

class SoftPositionEmbed(nn.Module):
  resolution: Tuple[int,int] = (64,64)
  hidden_dim: int = 64

  def setup(self):
    self.dense = nn.Dense(self.hidden_dim)
    self.grid = self.variable('constants', 'grid', build_grid, self.resolution).value

  def __call__(self, x):
    embed = self.dense(self.grid)

    return x + embed

class SlotAttentionBackbone(nn.Module):
  resolution: Tuple[int,int] = (64,64)
  hidden_dim: int = 64

  def setup(self):
    self.encoder = Encoder(self.hidden_dim)
    self.pos_embed = SoftPositionEmbed(self.resolution, self.hidden_dim)
    self.layer_norm = nn.LayerNorm()
    self.mlp = nn.Sequential([
        nn.Dense(self.hidden_dim),
        nn.relu,
        nn.Dense(self.hidden_dim)
    ])

  def __call__(self, x):

    x = self.encoder(x)
    x = self.pos_embed(x)

    b, h, w ,c = x.shape
    x = x.reshape((b, h*w, c))

    x = self.layer_norm(x)
    x = self.mlp(x)

    return x
