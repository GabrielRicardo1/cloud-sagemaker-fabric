"""Roda o job na máquina, com o mesmo arranjo de pastas que o SageMaker monta no container.

Lê o pedido de montar_pedido (o mesmo que iria para a AWS), troca os caminhos do S3
por pastas locais e copia cada entrada para o LocalPath dela, debaixo de uma raiz
temporária no lugar de /opt/ml/processing. Depois roda o entrypoint e copia de volta
o que ficou na pasta de saída. Se o pedido estiver montado errado (script ou dados
no lugar errado), quebra aqui do mesmo jeito que quebraria no SageMaker.

    python executa_local.py
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from job_processing import BASE_LOCAL, montar_pedido

AQUI = Path(__file__).parent
AMBIENTE_FALSO = {"bucket": "local", "regiao": "us-east-1",
                  "role_arn": "arn:aws:iam::000000000000:role/local"}


def executar(destino=None, entrada=None):
    entrada = Path(entrada or AQUI / "dados")
    destino = Path(destino or AQUI / "saida_local")
    pedido = montar_pedido("local", AMBIENTE_FALSO)
    origem = {"dados": entrada / "dados_brutos.csv", "code": AQUI / "limpa_dados.py"}

    with tempfile.TemporaryDirectory() as raiz:
        def local(caminho):
            return Path(raiz) / Path(caminho).relative_to(BASE_LOCAL)

        for ent in pedido["ProcessingInputs"]:
            pasta = local(ent["S3Input"]["LocalPath"])
            pasta.mkdir(parents=True)
            shutil.copy(origem[ent["InputName"]], pasta)

        saida = local(pedido["ProcessingOutputConfig"]["Outputs"][0]["S3Output"]["LocalPath"])
        saida.mkdir(parents=True)

        # o entrypoint é o do pedido; só o python e a raiz mudam
        _, script = pedido["AppSpecification"]["ContainerEntrypoint"]
        cmd = [sys.executable, str(local(script)),
               "--input", str(local(f"{BASE_LOCAL}/input/dados")), "--output", str(saida)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"o job falhou:\n{r.stdout}{r.stderr}")

        destino.mkdir(exist_ok=True)
        for arq in saida.iterdir():
            shutil.copy(arq, destino)
    # no log, a pasta temporária aparece com o nome que teria no container
    return destino, r.stdout.strip().replace(str(Path(raiz)), BASE_LOCAL).replace("\\", "/")


if __name__ == "__main__":
    pasta, log = executar()
    print(log)
    print(f"saída copiada para {pasta}")
