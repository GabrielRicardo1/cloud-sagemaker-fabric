"""The course data rebuilt from MNIST.

The two CSVs in the course material ("returns of 784 assets" and the "portfolio return" from 0 to 9)
are the first 50,000 MNIST training images and the 10,000 test images, with each pixel
divided by 256. Instead of versioning 240 MB of CSV, this module downloads MNIST
(11 MB, Google's public mirror), checks the SHA-256 and rebuilds the files. The rebuilt
files have the same SHA-256 as the ones in the course material.

    python course_mnist.py                  # downloads MNIST and checks it
    python course_mnist.py --csv            # also writes the two CSVs in the course format
    python course_mnist.py --channels <folder>   # train, validation and test for SageMaker
"""
import argparse
import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
FOLDER = HERE / "data" / "mnist"
MIRROR = "https://storage.googleapis.com/cvdf-datasets/mnist/"

FILES = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}

# SHA-256 of the CSVs in the course material (dados_treino/data.csv and dados_teste/data.csv)
COURSE_CSV = {
    "train": "404c7ac75db9d1655de131d8c37a6ba5605b65351045d8a46b59a389b771b0b6",
    "test": "d88f3f38051968425e4272f522397526ae4a1d1c2599c529cd2a71ef9a65963d",
}
N_TRAIN = 50_000

# how many images of each digit there are in the official MNIST test set
MNIST_TEST_CLASSES = [980, 1135, 1032, 1010, 982, 892, 958, 1028, 974, 1009]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(folder=FOLDER):
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        target = folder / name
        if not target.exists():
            with urllib.request.urlopen(MIRROR + name, timeout=120) as r:
                target.write_bytes(r.read())
        if _sha256(target) != expected:
            target.unlink()
            raise RuntimeError(f"{name} has a SHA-256 different from the official MNIST")
    return folder


def _idx(path, offset):
    with gzip.open(path) as f:
        return np.frombuffer(f.read(), np.uint8, offset=offset)


def load(folder=FOLDER):
    """(X_train, y_train, X_test, y_test) exactly as in the course CSVs."""
    download(folder)
    X_tr = _idx(folder / "train-images-idx3-ubyte.gz", 16).reshape(-1, 784)[:N_TRAIN] / 256.0
    y_tr = _idx(folder / "train-labels-idx1-ubyte.gz", 8)[:N_TRAIN].astype(int)
    X_te = _idx(folder / "t10k-images-idx3-ubyte.gz", 16).reshape(-1, 784) / 256.0
    y_te = _idx(folder / "t10k-labels-idx1-ubyte.gz", 8).astype(int)
    return X_tr, y_tr, X_te, y_te


def load_leftover(folder=FOLDER):
    """The 10,000 MNIST training images the course left out (rows 50,000 to 59,999)."""
    download(folder)
    X = _idx(folder / "train-images-idx3-ubyte.gz", 16).reshape(-1, 784)[N_TRAIN:] / 256.0
    y = _idx(folder / "train-labels-idx1-ubyte.gz", 8)[N_TRAIN:].astype(int)
    return X, y


def csv_lines(X, y):
    """Same text as the course CSV: target in the first column, no header, floats with repr."""
    for target, row in zip(y, X):
        yield ",".join([repr(float(target))] + [repr(float(v)) for v in row]) + "\n"


def write_csv(X, y, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="ascii", newline="") as f:
        f.writelines(csv_lines(X, y))
    return _sha256(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", action="store_true")
    p.add_argument("--channels", help="folder where train/, validation/ and test/ are written for sagemaker_jumpstart.py")
    a = p.parse_args()
    X_tr, y_tr, X_te, y_te = load()
    print(f"MNIST checked: {len(y_tr)} training images, {len(y_te)} test images")
    if a.csv:
        for name, X, y in (("train", X_tr, y_tr), ("test", X_te, y_te)):
            h = write_csv(X, y, HERE / "data" / f"{name}_data" / "data.csv")
            print(f"{name}_data/data.csv", "matches the course file" if h == COURSE_CSV[name] else "DIFFERS from the course file")
    if a.channels:
        X_val, y_val = load_leftover()
        for channel, X, y in (("train", X_tr, y_tr), ("validation", X_val, y_val), ("test", X_te, y_te)):
            write_csv(X, y, Path(a.channels) / channel / "data.csv")
        print(f"channels written to {a.channels}")
