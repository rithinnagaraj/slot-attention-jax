import numpy as np

def get_data_iterator(batch_size=32):
    while True:
        batch = np.random.uniform(0.1, 0.3, size=(batch_size, 64, 64, 3)).astype(np.float32)

        # Add 3 random squares
        for _ in range(3):
            y = np.random.randint(0, 54, size=(batch_size,))
            x = np.random.randint(0, 54, size=(batch_size,))
            colors = np.random.rand(batch_size, 3)

            # Make colors bright to stand out against the gray background
            colors = np.clip(colors + 0.5, 0, 1)

            for i in range(batch_size):
                batch[i, y[i]:y[i]+10, x[i]:x[i]+10, :] = colors[i]

        yield batch
