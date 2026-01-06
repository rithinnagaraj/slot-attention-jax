# Slot Attention JAX

A JAX/Flax implementation of Slot Attention for unsupervised object discovery.

## Project Structure

```
slot-attention-jax/
├── src/
│   ├── __init__.py          # Package exports
│   ├── encoder.py           # CNN Encoder, SoftPositionEmbed, SlotAttentionBackbone
│   ├── slot_attention.py    # SlotAttentionMechanism
│   ├── decoder.py           # Decoder for reconstruction
│   ├── model.py             # SlotAttentionAutoEncoder (main model)
│   ├── data.py              # Data generation utilities
│   ├── utils.py             # Model save/load and visualization
│   └── train.py             # Training script
├── README.md
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Training

Run the training script:

```bash
python -m src.train
```

### Using as a Library

```python
from src import SlotAttentionAutoEncoder, get_data_iterator
import jax
import jax.numpy as jnp

# Initialize model
model = SlotAttentionAutoEncoder(resolution=(64, 64), num_slots=4, iters=3, hidden_dim=64)
key = jax.random.PRNGKey(42)
dummy_x = jnp.zeros((1, 64, 64, 3))

# Initialize parameters
variables = model.init({'params': key, 'sampling': key}, dummy_x)
params, constants = variables['params'], variables['constants']

# Run inference
batch = next(get_data_iterator(batch_size=1))
recon, masks, slot_images = model.apply(
    {'params': params, 'constants': constants},
    batch,
    rngs={'sampling': key}
)
```

## Model Architecture

- **Encoder**: 4-layer CNN with ReLU activations
- **Positional Embedding**: Soft position embedding using grid coordinates
- **Slot Attention**: Iterative attention mechanism with GRU updates
- **Decoder**: Transposed CNN for reconstruction with mask prediction

## Configuration

Default hyperparameters:
- Resolution: 64x64
- Number of slots: 4
- Slot attention iterations: 3
- Hidden dimension: 64
- Learning rate: 2e-4
- Training steps: 50,000

## References

- [Object-Centric Learning with Slot Attention](https://arxiv.org/abs/2006.15055) - Locatello et al., 2020
