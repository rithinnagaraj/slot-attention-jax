import jax
import jax.numpy as jnp
import flax.linen as nn

class SlotAttentionMechanism(nn.Module):
  num_slots: int = 10
  iters: int = 3
  hidden_dim: int = 64
  epsilon: float = 1e-8

  def setup(self):
    self.slots_mu = self.param('slots_mu', nn.initializers.xavier_uniform(), (1, 1, self.hidden_dim))
    self.slots_log_sigma = self.param('slots_log_sigma', nn.initializers.xavier_uniform(), (1, 1, self.hidden_dim))

    self.q_proj = nn.Dense(self.hidden_dim, use_bias=False)
    self.k_proj = nn.Dense(self.hidden_dim, use_bias=False)
    self.v_proj = nn.Dense(self.hidden_dim, use_bias=False)

    self.gru = nn.GRUCell(features=self.hidden_dim)

    self.norm_inputs = nn.LayerNorm()
    self.norm_slots = nn.LayerNorm()
    self.norm_mlp = nn.LayerNorm()

    self.mlp = nn.Sequential([
        nn.Dense(self.hidden_dim * 2),
        nn.relu,
        nn.Dense(self.hidden_dim)
    ])

  def __call__(self, inputs):
    b, n, d = inputs.shape

    rng = self.make_rng('sampling')

    mu = self.slots_mu
    sigma = jnp.exp(self.slots_log_sigma)

    noise = jax.random.normal(rng, (b, self.num_slots, d))

    slots = mu + sigma * noise # slots = [B, K, D]

    inputs_norm = self.norm_inputs(inputs)
    k = self.k_proj(inputs_norm) # [B, N, D]
    v = self.v_proj(inputs_norm)# [B, N, D]

    k_transposed = jnp.swapaxes(k, -1, -2)

    for _ in range(self.iters):
      prev_slots = slots # [B, K, D]
      slots_norm = self.norm_slots(slots)

      q = self.q_proj(slots_norm) # q = [B, K, D]

      # Competition Step (Attention)
      dots = jnp.matmul(q, k_transposed) # dots = [B, K, N]
      dots = dots * (self.hidden_dim ** (-0.5))

      attn = nn.softmax(dots, axis=1)
      attn_sum = jnp.sum(attn, axis=-1, keepdims=True)

      updates = jnp.matmul(attn, v) # updates = [B, K, D]
      updates = updates / (attn_sum + self.epsilon) # normalization

      # GRU Step
      slots_flat = prev_slots.reshape(b*self.num_slots, d) # [B*K, D]
      updates_flat = updates.reshape(b*self.num_slots, d) # [B*K, D]

      new_slots_updated, _ = self.gru(slots_flat, updates_flat)
      slots = new_slots_updated.reshape(b, self.num_slots, d) # [B, K, D]

      slots = slots + self.mlp(self.norm_mlp(slots))

    return slots
