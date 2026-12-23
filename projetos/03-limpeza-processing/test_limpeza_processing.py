import ast
import json
from pathlib import Path

import boto3
import moto
import pandas as pd
import pytest

import ambiente_aws
import executa_local
import gera_dados_brutos
import job_processing
import limpa_dados

AQUI = Path(__file__).parent


# limpeza

def test_limpeza_dos_dados_gerados():
    limpo, rel = limpa_dados.limpar(gera_dados_brutos.gerar())
    assert rel["linhas_entrada"] == 105
    assert rel["duplicatas_removidas"] == 5
    assert len(limpo) == 100 and limpo["id"].is_unique
    assert limpo.isna().sum().sum() == 0
    # ids múltiplos de 15 não têm idade: 15, 30, 45, 60, 75, 90
    assert limpo.loc[limpo["idade_ausente"] == 1, "id"].tolist() == [15, 30, 45, 60, 75, 90]
    assert (limpo.loc[limpo["id"] % 10 == 0, "nome"] == "Desconhecido").all()
    assert limpa_dados.validar(limpo) == []


def test_mediana_vem_dos_dados_sem_duplicata():
    df = pd.DataFrame({"id": [1, 2, 2, 2, 3], "nome": list("abbbc"),
                       "idade": [20, 80, 80, 80, None], "salario": [1, 2, 2, 2, 3]})
    limpo, rel = limpa_dados.limpar(df)
    assert rel["mediana_idade"] == 50  # com as duplicatas seria 80
    assert limpo.loc[limpo["id"] == 3, "idade"].item() == 50


def test_id_repetido_com_valores_diferentes_para_o_job():
    df = pd.DataFrame({"id": [1, 1], "nome": ["a", "a"], "idade": [30, 31], "salario": [1, 1]})
    with pytest.raises(ValueError, match="ids repetidos"):
        limpa_dados.limpar(df)


def test_coluna_faltando():
    with pytest.raises(ValueError, match="colunas ausentes"):
        limpa_dados.limpar(pd.DataFrame({"id": [1]}))


def test_validacao_aponta_problemas():
    df = pd.DataFrame({"id": [1, 1], "nome": ["a", None], "idade": [30, 200], "salario": [0.0, 1.0]})
    erros = limpa_dados.validar(df)
    assert len(erros) == 4


def test_script_do_container_roda_em_python_39():
    # a imagem sklearn 1.2-1 da AWS usa Python 3.9: nada de sintaxe mais nova
    ast.parse((AQUI / "limpa_dados.py").read_text(encoding="utf-8"), feature_version=(3, 9))


def test_arquivo_bruto_versionado_e_o_do_gerador():
    salvo = pd.read_csv(AQUI / "dados" / "dados_brutos.csv")
    pd.testing.assert_frame_equal(salvo, gera_dados_brutos.gerar(), check_dtype=False)


# pedido do job e execução local

def test_pedido_bate_com_os_caminhos_do_script():
    amb = {"bucket": "b", "regiao": "sa-east-1", "role_arn": "arn:aws:iam::1:role/r"}
    p = job_processing.montar_pedido("j", amb)
    ent = {e["InputName"]: e["S3Input"] for e in p["ProcessingInputs"]}
    assert ent["dados"]["LocalPath"] == limpa_dados.ENTRADA
    assert p["ProcessingOutputConfig"]["Outputs"][0]["S3Output"]["LocalPath"] == limpa_dados.SAIDA
    assert p["AppSpecification"]["ContainerEntrypoint"][1] == ent["code"]["LocalPath"] + "/limpa_dados.py"
    assert p["AppSpecification"]["ImageUri"] == (
        "737474898029.dkr.ecr.sa-east-1.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3")


def test_regiao_sem_imagem():
    with pytest.raises(ValueError):
        job_processing.imagem_sklearn("ap-east-9")


def test_execucao_local(tmp_path):
    pasta, log = executa_local.executar(destino=tmp_path)
    rel = json.loads((pasta / "relatorio.json").read_text(encoding="utf-8"))
    assert rel["linhas_saida"] == 100
    assert "105 linhas lidas" in log
    assert len(pd.read_csv(pasta / "dados_limpos.csv")) == 100


def test_execucao_local_falha_com_dado_ruim(tmp_path):
    ruim = tmp_path / "entrada"
    ruim.mkdir()
    pd.DataFrame({"id": [1, 2], "nome": ["a", "b"], "idade": [30, 30],
                  "salario": [-5, 10]}).to_csv(ruim / "dados_brutos.csv", index=False)
    with pytest.raises(RuntimeError, match="validação falhou"):
        executa_local.executar(destino=tmp_path / "saida", entrada=ruim)


def test_preco_da_instancia():
    assert job_processing.preco_hora("ml.t3.medium", "us-east-1") == pytest.approx(0.05)
    assert job_processing.preco_hora("ml.t3.medium", "sa-east-1") > 0.05


# AWS simulada com moto

@pytest.fixture
def aws(monkeypatch):
    for k, v in {"AWS_ACCESS_KEY_ID": "teste", "AWS_SECRET_ACCESS_KEY": "teste"}.items():
        monkeypatch.setenv(k, v)
    with moto.mock_aws():
        yield


@pytest.mark.parametrize("regiao", ["us-east-1", "sa-east-1"])
def test_ambiente_criado_e_idempotente(aws, regiao):
    sessao = boto3.Session(region_name=regiao)
    amb = ambiente_aws.garantir_ambiente(sessao, espera=0)
    assert amb["bucket_novo"] and amb["role_nova"]
    assert amb["bucket"] == f"limpeza-processing-123456789012-{regiao}"

    de_novo = ambiente_aws.garantir_ambiente(sessao, espera=0)
    assert not de_novo["bucket_novo"] and not de_novo["role_nova"]
    assert de_novo["role_arn"] == amb["role_arn"]

    iam = sessao.client("iam")
    pol = iam.get_role_policy(RoleName=ambiente_aws.NOME_ROLE, PolicyName="acesso-job-limpeza")
    recursos = [s["Resource"] for s in pol["PolicyDocument"]["Statement"]]
    assert f"arn:aws:s3:::{amb['bucket']}/*" in recursos


def test_create_bucket_do_curso_quebra_na_virginia(aws):
    # o material passa LocationConstraint sempre; em us-east-1 a API recusa
    s3 = boto3.client("s3", region_name="us-east-1")
    with pytest.raises(s3.exceptions.ClientError, match="InvalidLocationConstraint"):
        s3.create_bucket(Bucket="qualquer", CreateBucketConfiguration={"LocationConstraint": "us-east-1"})


def test_role_sem_politica_e_corrigida(aws):
    # simula uma execução anterior que caiu logo depois do create_role
    iam = boto3.client("iam", region_name="us-east-1")
    iam.create_role(RoleName=ambiente_aws.NOME_ROLE,
                    AssumeRolePolicyDocument=json.dumps(ambiente_aws.CONFIANCA))
    ambiente_aws.garantir_ambiente(boto3.Session(region_name="us-east-1"), espera=0)
    assert iam.list_role_policies(RoleName=ambiente_aws.NOME_ROLE)["PolicyNames"] == ["acesso-job-limpeza"]


def test_job_submetido_e_saida_baixada(aws, tmp_path):
    sessao = boto3.Session(region_name="sa-east-1")
    amb = ambiente_aws.garantir_ambiente(sessao, espera=0)
    nome = job_processing.submeter(sessao, amb, nome="limpeza-teste")

    s3 = sessao.client("s3")
    chaves = {o["Key"] for o in s3.list_objects_v2(Bucket=amb["bucket"])["Contents"]}
    assert chaves == {"dados/input/dados_brutos.csv", "codigo/limpeza-teste/limpa_dados.py"}

    desc = sessao.client("sagemaker").describe_processing_job(ProcessingJobName=nome)
    assert desc["RoleArn"] == amb["role_arn"]
    assert desc["AppSpecification"]["ImageUri"].startswith("737474898029.dkr.ecr.sa-east-1")
    assert [e["InputName"] for e in desc["ProcessingInputs"]] == ["dados", "code"]

    # o moto não roda o container: a saída é gravada à mão, como o SageMaker faria
    executa_local.executar(destino=tmp_path / "container")
    for arq in ("dados_limpos.csv", "relatorio.json"):
        s3.upload_file(str(tmp_path / "container" / arq), amb["bucket"], f"dados/output/{nome}/{arq}")
    job_processing.aguardar_e_baixar(sessao, amb, nome, tmp_path / "baixado", intervalo=0)
    assert json.loads((tmp_path / "baixado" / "relatorio.json").read_text(encoding="utf-8"))["linhas_saida"] == 100
