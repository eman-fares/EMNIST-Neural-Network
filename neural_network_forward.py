
import numpy as np


# ==============================
# Activation Functions
# ==============================

def sigmoid(z):
    """Sigmoid activation function."""
    return 1 / (1 + np.exp(-z))


def relu(z):
    """ReLU activation function."""
    return np.maximum(0, z)


def softmax(z):
    """Stable Softmax activation function."""
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


# ==============================
# Parameter Initialization
# ==============================

def initialize_parameters(layer_sizes, activation):
    """Initialize weights and biases."""

    if activation not in ["relu", "sigmoid"]:
        raise ValueError("Activation must be 'relu' or 'sigmoid'")

    params = {}

    for l in range(1, len(layer_sizes)):

        fan_in = layer_sizes[l - 1]
        fan_out = layer_sizes[l]

        if activation == "relu":
            params[f"W{l}"] = (
                np.random.randn(fan_in, fan_out) * np.sqrt(2 / fan_in)
            )

        else:
            params[f"W{l}"] = (
                np.random.randn(fan_in, fan_out) * np.sqrt(1 / fan_in)
            )

        params[f"b{l}"] = np.zeros((1, fan_out))

    return params


# ==============================
# Forward Propagation
# ==============================

def forward(X, params, activation):
    """Perform forward propagation through the neural network."""

    if activation not in ["relu", "sigmoid"]:
        raise ValueError("Activation must be 'relu' or 'sigmoid'")

    cache = []
    A = X

    number_of_layers = len(params) // 2

    for l in range(1, number_of_layers + 1):

        A_prev = A

        W = params[f"W{l}"]
        b = params[f"b{l}"]

        Z = np.dot(A_prev, W) + b

        # Hidden layers
        if l < number_of_layers:

            if activation == "relu":
                A = relu(Z)
            else:
                A = sigmoid(Z)

        # Output layer
        else:
            A = softmax(Z)

        cache.append({
            "A_prev": A_prev,
            "Z": Z,
            "A": A
        })

    return A, cache



if __name__ == "__main__":

    layer_sizes = [784, 128, 64, 26]

    X = np.random.rand(5, 784)

    for activation in ["relu", "sigmoid"]:

        print(f"\nTesting {activation}:")

        params = initialize_parameters(layer_sizes, activation)

        output, cache = forward(X, params, activation)

        print("Output shape:", output.shape)
        print("Cache length:", len(cache))

        print("Output probabilities sum:")
        print(np.sum(output, axis=1))

        print("\nParameter shapes:")
        for key, value in params.items():
            print(key, value.shape)

        print("\nCache shapes:")
        for i, layer_cache in enumerate(cache, start=1):
            print(f"Layer {i}:")
            for key, value in layer_cache.items():
                print(key, value.shape)
