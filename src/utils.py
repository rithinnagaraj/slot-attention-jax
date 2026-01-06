from flax import serialization
import matplotlib.pyplot as plt

def save_model(params, filename="slot_attention_weights.msgpack"):
    with open(filename, "wb") as f:
        bytes_data = serialization.to_bytes(params)
        f.write(bytes_data)
    print(f"Model saved to {filename}")

def load_model(filename, template_params):
    with open(filename, "rb") as f:
        bytes_data = f.read()

    restored_params = serialization.from_bytes(template_params, bytes_data)
    print(f"Model loaded from {filename}")
    return restored_params

def test_and_visualize(model, params, constants, batch, rng_key):

    variables = {'params': params, 'constants': constants}

    (recon, masks, slot_images) = model.apply(variables, batch, rngs={'sampling': rng_key})

    img = batch[0]
    rec = recon[0]
    msks = masks[0] # [K, H, W, 1]

    num_slots = msks.shape[0]
    fig, axes = plt.subplots(1, num_slots + 2, figsize=(15, 4))

    # 1. Original
    axes[0].imshow(img)
    axes[0].set_title("Input")
    axes[0].axis('off')

    # 2. Reconstruction
    axes[1].imshow(rec)
    axes[1].set_title("Reconstruction")
    axes[1].axis('off')

    # 3. Individual Masks
    for i in range(num_slots):
        ax = axes[i + 2]
        ax.imshow(msks[i, ..., 0], cmap='gray', vmin=0, vmax=1)
        ax.set_title(f"Slot {i+1}")
        ax.axis('off')

    plt.tight_layout()
    plt.show()
