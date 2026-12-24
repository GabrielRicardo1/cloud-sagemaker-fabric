# Projeto 3: limpeza de dados com SageMaker Processing, Docker e Python

Um CSV de 105 linhas com duplicatas, nomes e idades faltando passa por um Processing Job do SageMaker e sai limpo para treinar modelo. No curso, o ambiente de trabalho é um container com Python, AWS CLI e o SDK do SageMaker; de dentro dele, um script cria a role e o bucket, outro sobe os dados e dispara o job numa `ml.t3.medium`.

Fiz sem conta na AWS. O que rodou e onde:

| parte | onde rodou |
|---|---|
| script de limpeza, com as pastas `/opt/ml/processing/...` que o SageMaker monta | local ([`executa_local.py`](executa_local.py)) e no CI dentro de container |
| o mesmo script em Python 3.9 e pandas 1.1.3, as versões da imagem de scikit-learn 1.2-1 da AWS | no CI |
| imagem Docker do ambiente de trabalho | build no CI (o Docker Desktop não sobe nesta máquina) |
| criação da role e do bucket, upload, submissão do job e download da saída | AWS simulada pelo [moto](https://github.com/getmoto/moto), nos testes e no notebook |
| o job de verdade na AWS | não rodou; o código está em [`job_processing.py`](job_processing.py) |

```mermaid
flowchart LR
    subgraph trabalho[Container do ambiente de trabalho]
        A[ambiente_aws.py<br>role e bucket] --> J[job_processing.py]
    end
    J -->|dados_brutos.csv<br>limpa_dados.py| S3[(S3)]
    J -->|create_processing_job| SM[SageMaker Processing<br>imagem sklearn 1.2-1<br>ml.t3.medium]
    S3 -->|/opt/ml/processing/input| SM
    SM -->|/opt/ml/processing/output| S3
    S3 -->|dados_limpos.csv<br>relatorio.json| J
```

## O que saiu

- **Duas falhas no script de configuração do curso aparecem só testando.** O `create_bucket` sempre passa `LocationConstraint`, e a API recusa esse parâmetro em us-east-1 (`InvalidLocationConstraint`, reproduzido no moto): na região padrão da AWS o projeto para na criação do bucket. E as políticas só são anexadas quando a role é criada; se a execução cai entre uma coisa e outra, a próxima diz "já existe" e segue com uma role sem permissão. Os dois casos têm teste.
- **A ordem duplicata, depois mediana, muda o número.** Com as 5 linhas repetidas a mediana da idade é 46; sem elas, 44,5. O curso já faz na ordem certa; um teste segura isso.
- **O arquivo tem 7 idades nulas, mas só 6 pessoas sem idade.** Uma das duplicatas é justamente uma linha sem idade (id 45). Contar nulos antes de deduplicar superestima o problema.
- **Imputar com a mediana deixa marca.** As 6 idades viram 44, a faixa 44-45 passa a ser a mais cheia do histograma e o desvio padrão cai de 14,2 para 13,7. Com 6% faltando é pouco; a coluna `idade_ausente` deixa o modelo saber quais vieram imputadas.
- **O job custaria menos de meio centavo.** 5 minutos de `ml.t3.medium` saem US$ 0,004 na Virgínia e US$ 0,0055 em São Paulo (preço de lista, Price List API de 22/12/2026). Para 100 linhas o custo é irrelevante; o que pesa é esperar o SageMaker subir uma instância a cada job. O Processing compensa quando o dado não cabe na máquina de quem roda ou quando a limpeza é uma etapa registrada de um pipeline.

![Distribuição da idade depois da limpeza, com as imputadas destacadas](figuras/idade-imputada.png)

## O que mudou em relação ao material

- **Job pela API, sem o SDK.** O curso usa o `ScriptProcessor` do SDK 2 do SageMaker. Ele sobe o script para o S3, declara o script como mais uma entrada do job (que cai em `/opt/ml/processing/input/code`) e chama `create_processing_job`. Escrevi essa chamada direto no boto3: fica à vista o que o job recebe, o código não depende do SDK (a versão 3 trocou a API inteira) e dá para testar no moto.
- **Imagem 1.2-1 no lugar da 0.23-1.** Conferi no [repositório da imagem](https://github.com/aws/sagemaker-scikit-learn-container/blob/1.2-1/requirements.txt) que ela vem com Python 3.9 e pandas 1.1.3. O script evita sintaxe nova (um teste faz o parse com a gramática do 3.9) e o CI roda a limpeza num container com essas versões.
- **Nada fixo da conta.** O curso deixa o id da conta escrito no nome do bucket e no ARN da role, em dois arquivos. Aqui sai do STS.
- **Permissão mínima.** No lugar de `AmazonS3FullAccess` e `AmazonSageMakerFullAccess`, uma política com o que um Processing Job usa: ler e gravar neste bucket, baixar a imagem do ECR, escrever log.
- **Saída validada.** O script grava `relatorio.json` (contagens e a mediana usada, para a inferência aplicar o mesmo valor), recusa id repetido com valores diferentes, que o `drop_duplicates` deixaria passar, e confere a saída antes de gravar. Se algo falha, o job termina como `Failed` em vez de subir um CSV ruim.
- **Um Dockerfile só.** O curso tem um para Intel e outro para Apple Silicon que diferem numa linha. Aqui o BuildKit escolhe o instalador do AWS CLI pela arquitetura.
- **Semente fixa no gerador**, para o CSV sair igual toda vez.

## Arquivos

| arquivo | o que faz |
|---|---|
| [`limpa_dados.py`](limpa_dados.py) | limpeza e validação; é o que roda dentro do container do Processing |
| [`gera_dados_brutos.py`](gera_dados_brutos.py) | gera `dados/dados_brutos.csv` |
| [`ambiente_aws.py`](ambiente_aws.py) | cria ou confere a role e o bucket |
| [`job_processing.py`](job_processing.py) | sobe dados e script, cria o job, espera e baixa a saída; `--precos` atualiza `dados/preco_processing.json` |
| [`executa_local.py`](executa_local.py) | roda o job na máquina com o arranjo de pastas do SageMaker |
| [`limpeza-processing.ipynb`](limpeza-processing.ipynb) | o projeto executado, com os números acima |
| [`test_limpeza_processing.py`](test_limpeza_processing.py) | 17 testes, os de AWS no moto |
| [`Dockerfile`](Dockerfile) | ambiente de trabalho: Python 3.12, AWS CLI v2, boto3 e pandas |

## Como rodar

Sem conta:

```
python gera_dados_brutos.py
python executa_local.py
python -m pytest
```

Com Docker e uma conta AWS de estudo:

```
docker build -t limpeza-processing .
docker run -it --rm -v ~/.aws:/root/.aws:ro limpeza-processing
python ambiente_aws.py
python job_processing.py
```

## Limites

- O job nunca rodou na AWS. O pedido é testado contra o moto, que confere os nomes e a estrutura dos campos mas não sobe container, não avalia permissões e não devolve tudo no `describe_processing_job`. A política mínima da role, em particular, não foi testada numa conta real.
- O tempo de provisionamento da instância, que é a maior parte da duração de um job pequeno, não foi medido.
- A imagem Docker foi construída só no CI (amd64). O caminho arm64 do Dockerfile não foi testado.
- O dado é sintético e pequeno, como no curso. As escolhas de limpeza (mediana, "Desconhecido" para nome) servem para este arquivo; com mais faltantes eu imputaria por grupo ou com modelo.
