import jax
import jax.numpy as jnp
import optax

from .model import SlotAttentionAutoEncoder
from .data import get_data_iterator
from .utils import test_and_visualize

def loss_fn(params, constants, batch, rng):
    variables = {'params': params, 'constants': constants}
    # Pass 'sampling' rng for the slots noise
    (recon, _, _) = model.apply(variables, batch, rngs={'sampling': rng})
    return jnp.mean((batch - recon) ** 2)

@jax.jit
def train_step(params, constants, opt_state, batch, rng):
    grad_fn = jax.value_and_grad(loss_fn)
    loss, grads = grad_fn(params, constants, batch, rng)

    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss

LR = 2e-4
STEPS = 50000

# Initialize Model
model = SlotAttentionAutoEncoder(resolution=(64, 64), num_slots=4, iters=3, hidden_dim=64)
key = jax.random.PRNGKey(42)
dummy_x = jnp.zeros((1, 64, 64, 3))

# Init Variables
variables = model.init({'params': key, 'sampling': key}, dummy_x)
params, constants = variables['params'], variables['constants']

# Optimizer
schedule = optax.warmup_cosine_decay_schedule(0.0, LR, 500, STEPS)
optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(schedule))
opt_state = optimizer.init(params)

print("Starting...")
train_iter = get_data_iterator(batch_size=32)

for step in range(STEPS):
    batch = next(train_iter)
    key, step_key = jax.random.split(key)

    params, opt_state, loss = train_step(params, constants, opt_state, batch, step_key)

    if step % 100 == 0:
        print(f"Step {step} | Loss: {loss:.6f}")

print("Running visualization on a new batch")
test_batch = next(get_data_iterator(batch_size=1))
key, vis_key = jax.random.split(key)

test_and_visualize(model, params, constants, test_batch, vis_key)
