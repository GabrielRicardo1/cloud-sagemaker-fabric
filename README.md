# Data science na nuvem com SageMaker e Microsoft Fabric

[![testes](https://github.com/GabrielRicardo1/cloud-sagemaker-fabric/actions/workflows/testes.yml/badge.svg)](https://github.com/GabrielRicardo1/cloud-sagemaker-fabric/actions/workflows/testes.yml)

Anotações e projetos do curso Cloud Computing Data Science (com Amazon SageMaker e Microsoft Fabric), um dos seis da Formação Cientista de Dados 4.0 da Data Science Academy.

Mesmo método dos outros cursos, agora com treino e deploy na nuvem. Nenhum projeto depende de conta na nuvem para ser conferido: os preços vêm da API pública da AWS, e o que o curso roda no SageMaker ou no Fabric tem uma versão que roda local, com o código de nuvem ao lado.

## Projetos

| # | projeto | técnicas | o que saiu dele |
|---|---|---|---|
| 1 | [Planejamento, design e orçamento de arquitetura](projetos/01-orcamento-arquitetura) | Price List API, preço por faixa, Savings Plans, S3, Glue, Athena, QuickSight, Kinesis, SageMaker, Redshift Serverless, EMR Serverless, OpenSearch, Bedrock, análise de sensibilidade | Três cenários orçados com preços reais da AWS e uma [calculadora](projetos/01-orcamento-arquitetura/calculadora/index.html) para mudar qualquer premissa. No pequeno, 88% é licença de BI; no grande, 80% é o endpoint de GPU, e o mesmo Llama 70B no Bedrock sai 24 vezes mais barato no volume do cenário. Para o endpoint empatar, cada instância teria que servir 7.900 tokens por segundo sem parar. |

![Composição do custo nos três cenários do projeto 1](projetos/01-orcamento-arquitetura/figuras/custo-por-camada.png)

## Como rodar

```
python -m venv .venv
.venv\Scripts\activate           # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-nuvem.txt   # só para a parte que roda na AWS
python -m pytest
jupyter lab
```
