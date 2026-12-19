# -*- coding: utf-8 -*-
"""EMNIST Letters Neural Network from Scratch."""

import numpy as np
from torchvision.datasets import EMNIST


CLASS_NAMES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
INPUT_SIZE = 784
OUTPUT_SIZE = 26


# ============================================================
# 1. DATA LOADING, PREPROCESSING, AND CLEANING
# ============================================================

def load_emnist_letters():
    """Download and load the EMNIST Letters dataset."""
    print("Downloading EMNIST Letters...")

    train = EMNIST(
        root="data",
        split="letters",
        train=True,
        download=True
    )

    test = EMNIST(
        root="data",
        split="letters",
        train=False,
        download=True
    )

    train_X = train.data.numpy()
    train_y = train.targets.numpy()

    test_X = test.data.numpy()
    test_y = test.targets.numpy()

    print("Dataset downloaded successfully!")

    return train_X, train_y, test_X, test_y


def fix_orientation(images):
    """Fix EMNIST image orientation."""
    images = np.asarray(images)

    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError(
            "Expected images with shape (number_of_images, 28, 28)."
        )

    return np.swapaxes(images, 1, 2)


def one_hot(y, n_classes=OUTPUT_SIZE):
    """Convert integer labels into one-hot encoded vectors."""
    y = np.asarray(y, dtype=int).reshape(-1)

    if np.any(y < 0) or np.any(y >= n_classes):
        raise ValueError(
            f"Labels must be between 0 and {n_classes - 1}."
        )

    return np.eye(n_classes, dtype=float)[y]


def clean_data(X, y):
    """Check image dimensions, sample counts, and finite values."""
    X = np.asarray(X)
    y = np.asarray(y).reshape(-1)

    if X.ndim != 3 or X.shape[1:] != (28, 28):
        raise ValueError(
            "Images must have shape (number_of_images, 28, 28)."
        )

    if len(X) != len(y):
        raise ValueError(
            "The number of images and labels must match."
        )

    if not np.isfinite(X).all():
        raise ValueError("Images contain NaN or infinite values.")

    if not np.isfinite(y).all():
        raise ValueError("Labels contain NaN or infinite values.")

    _, counts = np.unique(y, return_counts=True)

    print(
        "Classes:", len(counts),
        "| Minimum samples per class:", counts.min(),
        "| Maximum samples per class:", counts.max()
    )


def split_data(X, y, val_size=12480):
    """Shuffle and split data into training and validation sets."""
    if not 0 < val_size < len(X):
        raise ValueError(
            "val_size must be greater than 0 and smaller than the dataset."
        )

    indices = np.random.permutation(len(X))

    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    return (
        X[train_indices],
        y[train_indices],
        X[val_indices],
        y[val_indices]
    )


def load_and_preprocess_data():
    """Load EMNIST and return normalized, flattened, one-hot data."""

    raw_train_X, raw_train_y, raw_test_X, raw_test_y = (
        load_emnist_letters()
    )

    # Convert labels from 1-26 to 0-25.
    train_y = np.asarray(
        raw_train_y, dtype=int
    ).reshape(-1) - 1

    test_y = np.asarray(
        raw_test_y, dtype=int
    ).reshape(-1) - 1

    X_train_images = fix_orientation(raw_train_X)
    X_test_images = fix_orientation(raw_test_X)

    print("\nChecking training data:")
    clean_data(X_train_images, train_y)

    print("\nChecking test data:")
    clean_data(X_test_images, test_y)

    # Normalize pixels and flatten images.
    X_train_all = (
        X_train_images.astype(np.float32) / 255.0
    ).reshape(-1, INPUT_SIZE)

    X_test = (
        X_test_images.astype(np.float32) / 255.0
    ).reshape(-1, INPUT_SIZE)

    # One-hot encoding.
    y_train_all = one_hot(train_y)
    y_test = one_hot(test_y)

    # Train-validation split.
    X_train, y_train, X_val, y_val = split_data(
        X_train_all,
        y_train_all,
        val_size=12480
    )

    print("\nData shapes:")
    print("X_train:", X_train.shape, "| y_train:", y_train.shape)
    print("X_val:", X_val.shape, "| y_val:", y_val.shape)
    print("X_test:", X_test.shape, "| y_test:", y_test.shape)

    return (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        CLASS_NAMES
    )


# ============================================================
# 2. ACTIVATION FUNCTIONS AND NETWORK CONFIGURATION
# ============================================================

def sigmoid(z):
    """Sigmoid activation function."""
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def relu(z):
    """ReLU activation function."""
    return np.maximum(0, z)


def softmax(z):
    """Softmax activation function."""
    exp_z = np.exp(
        z - np.max(z, axis=1, keepdims=True)
    )

    return exp_z / np.sum(
        exp_z,
        axis=1,
        keepdims=True
    )


def get_network_configuration():
    """Get the network architecture from the user."""

    while True:
        try:
            num_hidden_layers = int(
                input("Enter number of hidden layers: ")
            )

            if num_hidden_layers < 1:
                print(
                    "Number of hidden layers must be at least 1."
                )
                continue

            break

        except ValueError:
            print("Please enter a valid integer.")

    hidden_layers = []

    for i in range(num_hidden_layers):

        while True:
            try:
                neurons = int(
                    input(
                        f"Enter number of neurons in hidden layer {i + 1}: "
                    )
                )

                if neurons < 1:
                    print(
                        "Number of neurons must be at least 1."
                    )
                    continue

                hidden_layers.append(neurons)
                break

            except ValueError:
                print("Please enter a valid integer.")

    while True:
        activation = input(
            "Choose activation function (relu/sigmoid): "
        ).strip().lower()

        if activation in ("relu", "sigmoid"):
            break

        print(
            "Invalid activation function. Please choose relu or sigmoid."
        )

    layer_sizes = (
        [INPUT_SIZE] + hidden_layers + [OUTPUT_SIZE]
    )

    return layer_sizes, activation


def initialize_parameters(layer_sizes, activation):
    """Initialize weights and biases."""

    if activation not in ("relu", "sigmoid"):
        raise ValueError(
            "Activation must be 'relu' or 'sigmoid'."
        )

    params = {}

    for layer in range(1, len(layer_sizes)):

        fan_in = layer_sizes[layer - 1]
        fan_out = layer_sizes[layer]

        if activation == "relu":

            # He initialization.
            params[f"W{layer}"] = (
                np.random.randn(fan_in, fan_out)
                * np.sqrt(2.0 / fan_in)
            )

        else:

            # Xavier initialization.
            params[f"W{layer}"] = (
                np.random.randn(fan_in, fan_out)
                * np.sqrt(2.0 / (fan_in + fan_out))
            )

        params[f"b{layer}"] = np.zeros(
            (1, fan_out)
        )

    return params


# ============================================================
# 3. FORWARD PROPAGATION
# ============================================================

def forward(X, params, activation):
    """Run forward propagation."""

    if activation not in ("relu", "sigmoid"):
        raise ValueError(
            "Activation must be 'relu' or 'sigmoid'."
        )

    X = np.asarray(X)

    if X.ndim != 2:
        raise ValueError(
            "X must be a 2D array with shape (samples, features)."
        )

    cache = []
    A = X

    number_of_layers = len(params) // 2

    for layer in range(1, number_of_layers + 1):

        A_prev = A

        W = params[f"W{layer}"]
        b = params[f"b{layer}"]

        # Linear calculation.
        Z = A_prev @ W + b

        # Hidden layers.
        if layer < number_of_layers:

            if activation == "relu":
                A = relu(Z)

            else:
                A = sigmoid(Z)

        # Output layer.
        else:
            A = softmax(Z)

        cache.append({
            "A_prev": A_prev,
            "Z": Z,
            "A": A
        })

    return A, cache


# ============================================================
# 4. LOSS, BACKPROPAGATION, AND PARAMETER UPDATES
# ============================================================

def sigmoid_derivative(a):
    """Derivative of sigmoid."""
    return a * (1.0 - a)


def relu_derivative(z):
    """Derivative of ReLU."""
    return (z > 0).astype(float)


def loss(y_true, y_pred):
    """Calculate cross-entropy loss."""

    return -np.sum(
        y_true * np.log(y_pred + 1e-12)
    ) / y_true.shape[0]


def backward(y, params, cache, activation):
    """Calculate gradients using backpropagation."""

    number_of_layers = len(cache)
    m = y.shape[0]

    grads = {}

    # Softmax + Cross-Entropy derivative.
    dZ = (cache[-1]["A"] - y) / m

    for layer in range(number_of_layers, 0, -1):

        grads[f"dW{layer}"] = (
            cache[layer - 1]["A_prev"].T @ dZ
        )

        grads[f"db{layer}"] = np.sum(
            dZ,
            axis=0,
            keepdims=True
        )

        if layer > 1:

            dA_prev = dZ @ params[f"W{layer}"].T

            previous_layer = cache[layer - 2]

            if activation == "sigmoid":

                dZ = (
                    dA_prev
                    * sigmoid_derivative(previous_layer["A"])
                )

            else:

                dZ = (
                    dA_prev
                    * relu_derivative(previous_layer["Z"])
                )

    return grads


def update_parameters(params, grads, learning_rate):
    """Update weights and biases using gradient descent."""

    number_of_layers = len(params) // 2

    for layer in range(1, number_of_layers + 1):

        params[f"W{layer}"] -= (
            learning_rate * grads[f"dW{layer}"]
        )

        params[f"b{layer}"] -= (
            learning_rate * grads[f"db{layer}"]
        )

    return params


def gradient_check(
    forward_function,
    initialize_function,
    activation,
    eps=1e-5
):
    """Compare analytical and numerical gradients."""

    np.random.seed(1)

    params = initialize_function(
        [5, 4, 3, 3],
        activation
    )

    X = np.random.randn(6, 5)

    y = np.eye(3)[
        np.random.randint(0, 3, 6)
    ]

    _, cache = forward_function(
        X,
        params,
        activation
    )

    grads = backward(
        y,
        params,
        cache,
        activation
    )

    worst_difference = 0.0

    for name in params:

        for index in np.ndindex(params[name].shape):

            original_value = params[name][index]

            params[name][index] = original_value + eps

            loss_plus = loss(
                y,
                forward_function(X, params, activation)[0]
            )

            params[name][index] = original_value - eps

            loss_minus = loss(
                y,
                forward_function(X, params, activation)[0]
            )

            params[name][index] = original_value

            numerical_gradient = (
                loss_plus - loss_minus
            ) / (2 * eps)

            analytical_gradient = grads[
                "d" + name
            ][index]

            difference = abs(
                numerical_gradient - analytical_gradient
            )

            worst_difference = max(
                worst_difference,
                difference
            )

    status = (
        "PASS"
        if worst_difference < 1e-5
        else "CHECK"
    )

    print(
        f"{activation}: maximum gradient difference = "
        f"{worst_difference:.2e} [{status}]"
    )


# ============================================================
# 5. TRAINING, EVALUATION, AND PREDICTION
# ============================================================

def accuracy(y_true, y_pred):
    """Calculate classification accuracy."""

    true_labels = np.argmax(y_true, axis=1)
    predicted_labels = np.argmax(y_pred, axis=1)

    return np.mean(
        true_labels == predicted_labels
    )


def evaluate(
    X,
    y,
    params,
    activation,
    batch_size=5000
):
    """Evaluate loss and accuracy in batches."""

    total_loss = 0.0
    all_probabilities = []

    for start in range(0, X.shape[0], batch_size):

        X_batch = X[start:start + batch_size]
        y_batch = y[start:start + batch_size]

        probabilities, _ = forward(
            X_batch,
            params,
            activation
        )

        total_loss += (
            loss(y_batch, probabilities)
            * len(X_batch)
        )

        all_probabilities.append(probabilities)

    probabilities = np.vstack(all_probabilities)

    average_loss = total_loss / X.shape[0]

    return (
        average_loss,
        accuracy(y, probabilities)
    )


def predict(
    sample,
    params,
    activation,
    class_names=CLASS_NAMES
):
    """Predict the letter represented by one preprocessed sample."""

    sample = np.asarray(
        sample,
        dtype=float
    ).reshape(1, -1)

    if sample.shape[1] != INPUT_SIZE:
        raise ValueError(
            f"Expected one flattened image with {INPUT_SIZE} features."
        )

    probabilities, _ = forward(
        sample,
        params,
        activation
    )

    predicted_index = np.argmax(
        probabilities[0]
    )

    predicted_letter = class_names[predicted_index]

    print(
        f"Predicted class: {predicted_letter}"
    )

    return predicted_letter


def train(
    X_train,
    y_train,
    X_val,
    y_val,
    params,
    activation,
    learning_rate,
    epochs,
    batch_size=128
):
    """Train the network using mini-batch gradient descent."""

    number_of_samples = X_train.shape[0]

    for epoch in range(1, epochs + 1):

        indices = np.random.permutation(
            number_of_samples
        )

        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]

        for start in range(
            0,
            number_of_samples,
            batch_size
        ):

            X_batch = X_shuffled[
                start:start + batch_size
            ]

            y_batch = y_shuffled[
                start:start + batch_size
            ]

            _, cache = forward(
                X_batch,
                params,
                activation
            )

            grads = backward(
                y_batch,
                params,
                cache,
                activation
            )

            params = update_parameters(
                params,
                grads,
                learning_rate
            )

        # Evaluate training and validation performance.
        train_loss, train_accuracy = evaluate(
            X_train,
            y_train,
            params,
            activation
        )

        val_loss, val_accuracy = evaluate(
            X_val,
            y_val,
            params,
            activation
        )

        print(
            f"Epoch {epoch}/{epochs} | "
            f"train loss: {train_loss:.4f}, "
            f"accuracy: {train_accuracy:.4f} | "
            f"validation loss: {val_loss:.4f}, "
            f"accuracy: {val_accuracy:.4f}"
        )

    return params


# ============================================================
# 6. MAIN
# ============================================================

def get_positive_float(prompt):
    """Read a positive floating-point value."""

    while True:

        try:
            value = float(input(prompt))

            if value <= 0:
                print("Please enter a value greater than 0.")
                continue

            return value

        except ValueError:
            print("Please enter a valid number.")


def get_positive_int(prompt):
    """Read a positive integer."""

    while True:

        try:
            value = int(input(prompt))

            if value <= 0:
                print(
                    "Please enter an integer greater than 0."
                )
                continue

            return value

        except ValueError:
            print("Please enter a valid integer.")


def main():

    print(
        "Gradient check (backpropagation vs numerical gradients):"
    )

    gradient_check(
        forward,
        initialize_parameters,
        "sigmoid"
    )

    gradient_check(
        forward,
        initialize_parameters,
        "relu"
    )

    print()

    # Get network configuration.
    layer_sizes, activation = get_network_configuration()

    print("\nNetwork architecture:", layer_sizes)
    print("Activation function:", activation)

    learning_rate = get_positive_float(
        "Learning rate (e.g. 0.01): "
    )

    epochs = get_positive_int(
        "Number of epochs (e.g. 10): "
    )

    # Load and preprocess data.
    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        class_names
    ) = load_and_preprocess_data()

    # Initialize network parameters.
    params = initialize_parameters(
        layer_sizes,
        activation
    )

    # Train the network.
    params = train(
        X_train,
        y_train,
        X_val,
        y_val,
        params,
        activation,
        learning_rate,
        epochs
    )

    # Evaluate on the test set.
    test_loss, test_accuracy = evaluate(
        X_test,
        y_test,
        params,
        activation
    )

    print(
        f"\nTEST | loss: {test_loss:.4f} | "
        f"accuracy: {test_accuracy:.4f}"
    )

    # Predict one random test sample.
    random_index = np.random.randint(
        len(X_test)
    )

    print("\nPredicting one random test sample:")

    predict(
        X_test[random_index],
        params,
        activation,
        class_names
    )

    print(
        "True class:",
        class_names[np.argmax(y_test[random_index])]
    )


if __name__ == "__main__":
    main()