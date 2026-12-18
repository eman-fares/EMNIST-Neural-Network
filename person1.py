import numpy as np
from torchvision.datasets import EMNIST

CLASS_NAMES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")  # A-Z labels


def load_emnist_letters():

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
    """Fix orientation."""
    images = np.asarray(images)  # NumPy array
    return np.swapaxes(images, 1, 2) if images.ndim == 3 else images.T  # swap axes


def one_hot(y, n_classes=26):
    """One-hot encode."""
    y = np.asarray(y, dtype=int).reshape(-1)  # 0-25 ints
    return np.eye(n_classes)[y]  # identity rows


def clean_data(X, y):
    """Clean data."""
    X = np.asarray(X)  # NumPy X
    y = np.asarray(y).reshape(-1)  # 1D y
    assert not np.isnan(X).any() and not np.isinf(X).any()  # finite X
    assert not np.isnan(y).any() and not np.isinf(y).any()  # finite y
    assert X.ndim == 3 and X.shape[1:] == (28, 28)  # 28x28 shape
    assert len(X) == len(y)  # match lengths
    _, counts = np.unique(y, return_counts=True)  # class counts
    print("Classes:", len(counts), "Min:", counts.min(), "Max:", counts.max())  # balance log


def split_data(X, y, val_size=12480):
    """Train/val split."""
    idx = np.random.permutation(len(X))  # shuffle data
    val_idx, train_idx = idx[:val_size], idx[val_size:]  # split indices
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]  # return splits


def load_and_preprocess_data(raw_train_X=None, raw_train_y=None, raw_test_X=None, raw_test_y=None, mat_path="emnist-letters.mat"):
    """Data pipeline."""
    if raw_train_X is None:  # auto load
        raw_train_X, raw_train_y, raw_test_X, raw_test_y = load_emnist_letters()  # load mat

    train_y = np.asarray(raw_train_y, dtype=int).reshape(-1) - 1  # shift 0-25
    test_y = np.asarray(raw_test_y, dtype=int).reshape(-1) - 1  # shift 0-25

    X_train_img = fix_orientation(raw_train_X)  # fix train
    X_test_img = fix_orientation(raw_test_X)  # fix test

    clean_data(X_train_img, train_y)  # clean train
    clean_data(X_test_img, test_y)  # clean test

    X_train_all = (X_train_img / 255.0).reshape(-1, 784)  # norm & flatten
    X_test = (X_test_img / 255.0).reshape(-1, 784)  # norm & flatten

    y_train_all = one_hot(train_y, 26)  # encode train
    y_test = one_hot(test_y, 26)  # encode test

    X_train, y_train, X_val, y_val = split_data(X_train_all, y_train_all)  # split data
    return X_train, y_train, X_val, y_val, X_test, y_test, CLASS_NAMES  # team output

if __name__ == "__main__":

    print("Loading EMNIST Dataset...")

    X_train, y_train, X_val, y_val, X_test, y_test, class_names = load_and_preprocess_data()

    print("\nDataset loaded successfully!")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:", X_val.shape)
    print("y_val:", y_val.shape)
    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)
    print("Classes:", class_names)
    
    import matplotlib.pyplot as plt

for i in range(5):
    image = X_train[i].reshape(28, 28)
    label = np.argmax(y_train[i])

    plt.subplot(1, 5, i + 1)
    plt.imshow(image, cmap="gray")
    plt.title(CLASS_NAMES[label])
    plt.axis("off")

plt.show()