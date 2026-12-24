# Projeto 10: pipeline de ML com MLflow no Microsoft Fabric

[English](README.md) · **Português**

No curso, o pipeline todo fica num notebook do Fabric. Ele lê um parquet público do Azure Open Datasets e prevê a progressão do diabetes um ano depois da consulta, a partir de idade, sexo, IMC, pressão e seis exames de sangue. Em seguida treina uma regressão linear e uma árvore de decisão de profundidade 5, registra as duas como runs de um experimento MLflow, compara o R² de treino e de teste, escolhe a melhor e faz o deploy. A lição da aula é o overfitting: a árvore vai bem no treino e mal no teste.

Rodei o mesmo fluxo na máquina, com um MLflow local (banco SQLite e registro de modelos). O código para o Fabric está em [`fabric/project10_fabric.py`](fabric/project10_fabric.py) e **não foi executado**, porque não tenho conta no Fabric.

![R² de teste em 500 divisões diferentes](figures/r2-by-split.png)

## O que saiu

- **Os dados são o `load_diabetes` do scikit-learn.** A pasta `mlsamples/diabetes` do Azure tem um único parquet de 13,5 KB com os 442 pacientes do artigo do LARS (Efron, Hastie, Johnstone e Tibshirani, 2004), sem padronização e idênticos, valor a valor, à base que vem no scikit-learn. O SHA-256 bate com o manifest que o próprio Azure publica. Não há linhas repetidas nem zeros fazendo papel de dado ausente.
- **A conclusão do curso vale, mas a divisão dele é atípica.** Em 500 divisões 70/30, a árvore não ganha da linear no teste nenhuma vez. Só que a divisão com `random_state=0` está entre as 5% piores para a linear: R² de teste 0,39, quando a média é 0,48. A distância entre treino e teste da linear nessa divisão é de 0,16, contra 0,04 na média. Olhando só o número da aula, parece que a linear também tem overfitting. Não tem: com 10 coeficientes para 309 pacientes, essa distância vem quase toda do sorteio.
- **A árvore do curso dá um número diferente a cada execução.** `DecisionTreeRegressor(max_depth = 5)` sem `random_state` embaralha a ordem das colunas, e quando dois cortes empatam fica o primeiro. Na mesma divisão, o R² de teste vai de 0,08 a 0,14 conforme a semente, com 47 valores diferentes em 100 sementes. Nas duas vezes em que rodei a função original, saiu 0,094 e 0,105.
- **A melhor árvore é rasa e ainda perde.** Em validação cruzada 5 x 20, a árvore chega ao maior R² de teste com profundidade 2 (0,33). Com a profundidade 5 do curso cai para 0,24 e, sem limite, fica negativa (-0,13), pior que prever a média para todos. A linear dá 0,48 na mesma validação.
- **Quase todo o sinal está em duas colunas.** IMC e S5 (provavelmente o log dos triglicerídeos) sozinhos dão R² de 0,44, 92% do modelo com as dez. Regularizar com Ridge não muda nada. Em erro absoluto, a linear erra 55,7 pontos de progressão na divisão do curso, contra 71,4 de quem chutasse a média do treino. Numa escala de 25 a 346, é um modelo fraco, e trocar de algoritmo não ajuda: Ridge empata e toda árvore fica abaixo.
- **Com o MLflow atual, o `log_model` do curso quebra na árvore.** A partir do 3.14, fora do Databricks, o MLflow grava o scikit-learn no formato skops, que recusa o objeto `Tree` da árvore se ele não for declarado confiável. Conferi nos pacotes: até o 3.13 o padrão era cloudpickle. A run da árvore fica como FAILED, mas com as métricas já gravadas. No Fabric vale a versão do MLflow que vem no runtime, e eu não conferi qual é.
- **Pela documentação, o modelo do jeito que o curso salva não entra no PREDICT.** O PREDICT, deploy em lote do Fabric, exige modelo MLflow com assinatura, e o `log_model` do curso não grava nenhuma. O autolog que o Fabric liga sozinho usa `exclusive=True`, que não grava nada em runs abertas com `mlflow.start_run()`. Testei a mesma chamada aqui: as runs saem só com o parâmetro `estimator` e as duas métricas.

![Treino e teste da árvore por profundidade](figures/depth-curve.png)

## O que mudou em relação ao material

O fluxo é o mesmo: parquet, divisão 70/30 com semente 0, dois modelos, experimento `dsacloudprojeto10`, escolha pelo R² de teste, registro e deploy. Mudanças:

- `X` e `y` como DataFrame em vez de `.values`, para a assinatura do modelo guardar o nome das colunas, que o PREDICT usa para casar com a tabela;
- `log_model` com `signature` e `input_example`, e o tipo `Tree` declarado confiável quando o MLflow tem o parâmetro `skops_trusted_types`;
- `random_state=0` na árvore;
- RMSE e os hiperparâmetros de cada modelo também vão para o MLflow;
- o gráfico do curso desenha as barras de treino e teste na mesma posição, uma sobre a outra; aqui ficam lado a lado ([`figures/course-train-test.png`](figures/course-train-test.png));
- no Fabric, `mlflow.autolog(disable=True)` no início, a escolha do melhor modelo feita por código, o registro com `mlflow.register_model` e o deploy com `MLFlowTransformer` gravando as previsões numa tabela Delta.

O deploy local é o equivalente em lote: carregar `models:/diabetes-progressao/<versão>` do registro e pontuar uma tabela. O teste confere que o modelo carregado do registro devolve as mesmas previsões do modelo treinado em memória.

## Arquivos

| arquivo | o que faz |
|---|---|
| [`mlflow-diabetes.ipynb`](mlflow-diabetes.ipynb) | o projeto executado: dados, fluxo do curso no MLflow, as checagens, registro e deploy |
| [`pipeline_mlflow_diabetes.py`](pipeline_mlflow_diabetes.py) | download com SHA-256, divisão, treino com MLflow, escolha, registro, pontuação e as contas das divisões repetidas e da curva de profundidade |
| [`fabric/project10_fabric.py`](fabric/project10_fabric.py) | o notebook para o Fabric, com Spark, MLflow do workspace e PREDICT (não executado) |
| [`test_pipeline_mlflow_diabetes.py`](test_pipeline_mlflow_diabetes.py) | 11 testes: parquet igual ao do manifest e ao do scikit-learn, números da divisão do curso, árvore sem semente, divisões repetidas, curva de profundidade e o pipeline do MLflow de ponta a ponta num tracking temporário |
| `data/diabetes.parquet` | o arquivo do Azure Open Datasets, versionado por ter 13,5 KB |

## Como rodar

```
python -m pytest
jupyter lab mlflow-diabetes.ipynb
```

O notebook recria a cada execução um MLflow local em `<pasta temporária>/mlflow-project10`, com o banco SQLite e os artefatos. Fica fora do repositório porque, no Windows, o caminho da pasta somado ao que o MLflow cria por baixo passou do limite de 260 caracteres. Para ver o experimento e o registro na interface do MLflow:

```
mlflow ui --backend-store-uri sqlite:///<pasta temporária>/mlflow-project10/mlflow.db
```

## Limites

- Nada rodou no Fabric. O arquivo em `fabric/` é a tradução do fluxo local para o notebook do Fabric, com a API do PREDICT tirada da documentação da Microsoft; não sei se roda sem ajuste.
- A afirmação sobre o autolog do Fabric junta duas coisas: o que a documentação diz sobre a chamada padrão e o comportamento de `exclusive=True` testado no MLflow local. Não vi isso acontecer num workspace.
- 442 pacientes é pouco para qualquer conclusão clínica. O projeto é sobre o pipeline e a comparação entre modelos; nenhum número daqui serve para decidir tratamento.
