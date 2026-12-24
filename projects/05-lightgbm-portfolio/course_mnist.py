"""Os dados do curso a partir do MNIST.

Os dois CSVs do material ("retornos de 784 ativos" e o "retorno do portfólio" de 0 a 9)
são as 50.000 primeiras imagens de treino do MNIST e as 10.000 de teste, com cada pixel
dividido por 256. Em vez de versionar 240 MB de CSV, este módulo baixa o MNIST
(11 MB, espelho público do Google), confere o SHA-256 e reconstrói os arquivos. Os
arquivos reconstruídos têm o mesmo SHA-256 dos que vêm no material.

    python mnist_curso.py              # baixa o MNIST e confere
    python mnist_curso.py --csv        # grava também os dois CSVs no formato do curso
    python mnist_curso.py --canais <pasta>   # treino, validação e teste para o SageMaker
"""
import argparse
import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

AQUI = Path(__file__).parent
PASTA = AQUI / "dados" / "mnist"
ESPELHO = "https://storage.googleapis.com/cvdf-datasets/mnist/"

ARQUIVOS = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}

# SHA-256 dos CSVs que vêm no material do curso (dados_treino/data.csv e dados_teste/data.csv)
CSV_CURSO = {
    "treino": "404c7ac75db9d1655de131d8c37a6ba5605b65351045d8a46b59a389b771b0b6",
    "teste": "d88f3f38051968425e4272f522397526ae4a1d1c2599c529cd2a71ef9a65963d",
}
N_TREINO = 50_000

# quantas imagens de cada dígito há no teste oficial do MNIST
CLASSES_TESTE_MNIST = [980, 1135, 1032, 1010, 982, 892, 958, 1028, 974, 1009]


def _sha256(caminho):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def baixar(pasta=PASTA):
    pasta.mkdir(parents=True, exist_ok=True)
    for nome, esperado in ARQUIVOS.items():
        destino = pasta / nome
        if not destino.exists():
            with urllib.request.urlopen(ESPELHO + nome, timeout=120) as r:
                destino.write_bytes(r.read())
        if _sha256(destino) != esperado:
            destino.unlink()
            raise RuntimeError(f"{nome} veio com SHA-256 diferente do MNIST oficial")
    return pasta


def _idx(caminho, deslocamento):
    with gzip.open(caminho) as f:
        return np.frombuffer(f.read(), np.uint8, offset=deslocamento)


def carregar(pasta=PASTA):
    """(X_treino, y_treino, X_teste, y_teste) exatamente como nos CSVs do curso."""
    baixar(pasta)
    X_tr = _idx(pasta / "train-images-idx3-ubyte.gz", 16).reshape(-1, 784)[:N_TREINO] / 256.0
    y_tr = _idx(pasta / "train-labels-idx1-ubyte.gz", 8)[:N_TREINO].astype(int)
    X_te = _idx(pasta / "t10k-images-idx3-ubyte.gz", 16).reshape(-1, 784) / 256.0
    y_te = _idx(pasta / "t10k-labels-idx1-ubyte.gz", 8).astype(int)
    return X_tr, y_tr, X_te, y_te


def carregar_sobra(pasta=PASTA):
    """As 10.000 imagens de treino do MNIST que o curso deixou de fora (linhas 50.000 a 59.999)."""
    baixar(pasta)
    X = _idx(pasta / "train-images-idx3-ubyte.gz", 16).reshape(-1, 784)[N_TREINO:] / 256.0
    y = _idx(pasta / "train-labels-idx1-ubyte.gz", 8)[N_TREINO:].astype(int)
    return X, y


def linhas_csv(X, y):
    """Mesmo texto do CSV do curso: alvo na primeira coluna, sem cabeçalho, float com repr."""
    for alvo, linha in zip(y, X):
        yield ",".join([repr(float(alvo))] + [repr(float(v)) for v in linha]) + "\n"


def gravar_csv(X, y, destino):
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    with open(destino, "w", encoding="ascii", newline="") as f:
        f.writelines(linhas_csv(X, y))
    return _sha256(destino)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", action="store_true")
    p.add_argument("--canais", help="pasta onde gravar treino/, validacao/ e teste/ para o sagemaker_jumpstart.py")
    a = p.parse_args()
    X_tr, y_tr, X_te, y_te = carregar()
    print(f"MNIST conferido: {len(y_tr)} imagens de treino, {len(y_te)} de teste")
    if a.csv:
        for nome, X, y in (("treino", X_tr, y_tr), ("teste", X_te, y_te)):
            h = gravar_csv(X, y, AQUI / "dados" / f"dados_{nome}" / "data.csv")
            print(f"dados_{nome}/data.csv", "igual ao do curso" if h == CSV_CURSO[nome] else "DIFERENTE do curso")
    if a.canais:
        X_val, y_val = carregar_sobra()
        for canal, X, y in (("treino", X_tr, y_tr), ("validacao", X_val, y_val), ("teste", X_te, y_te)):
            gravar_csv(X, y, Path(a.canais) / canal / "data.csv")
        print(f"canais gravados em {a.canais}")
