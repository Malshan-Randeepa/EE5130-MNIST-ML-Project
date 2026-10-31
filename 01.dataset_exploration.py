
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Display dataset information
print("Training images shape:", x_train.shape)
print("Training labels shape:", y_train.shape)

print("Testing images shape:", x_test.shape)
print("Testing labels shape:", y_test.shape)

print("Pixel value range:", x_train.min(), "-", x_train.max())

# Display first 10 images
plt.figure(figsize=(12, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i], cmap="gray")
    plt.title(f"Label: {y_train[i]}")
    plt.axis("off")

plt.tight_layout()
plt.show()

# Examine one image
sample_image = x_train[0]

print("Single image shape:", sample_image.shape)
print("Data type:", sample_image.dtype)

print("\nPixel values (first 5 rows):")
print(sample_image[:5])

print("\nActual digit:", y_train[0])
