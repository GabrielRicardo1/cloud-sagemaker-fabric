# Projeto 2: busca de hiperparâmetros de um XGBoost, do SageMaker para a máquina local

[English](README.md) · **Português**

Prever a nota de qualidade de vinhos portugueses (de 3 a 9) a partir de 11 medidas químicas, com as bases de vinho branco e tinto da [UCI](https://archive.ics.uci.edu/dataset/186/wine+quality). No curso, os dados vão para o S3 e o SageMaker roda 28 jobs de busca bayesiana de hiperparâmetros do XGBoost (`HyperparameterTuner`); o modelo final tem MSE de 0,456 com a previsão arredondada.

Eu não uso conta na AWS, então rodei tudo local: a busca do SageMaker virou um estudo do Optuna (também bayesiano, TPE), no mesmo espaço de hiperparâmetros e com a mesma métrica. O fluxo equivalente para o SageMaker está em [`sagemaker_hpo.py`](sagemaker_hpo.py), escrito e **não executado**.

![Cópias do treino no teste](figures/leakage.png)

O que mudou em relação ao material:

- **A busca não ganhou do XGBoost padrão.** Reproduzindo o pipeline do curso, os hiperparâmetros que o tuner escolheu dão MSE arredondado de 0,452 (média de 10 sementes; o curso reporta 0,456). O XGBoost com os parâmetros padrão dá 0,451.
- **18% da base é linha repetida, e 26% do teste do curso tem cópia exata no treino.** São 1.177 linhas idênticas a outras (mesmas medidas, mesmo tipo, mesma nota). Nas 251 linhas de teste com cópia, o modelo acerta a nota exata 95% das vezes; nas outras 724, acerta 54%.
- **A validação com cópias empurra a busca para árvores fundas e promete um erro que não vem.** Repetindo a busca do curso com 8 sementes, ela escolhe `max_depth` 7 (o teto da faixa) em 7 de 8 vezes com as cópias, e fica em 4 ou 5 em 7 de 8 vezes sem elas. Com as cópias, a validação mostra RMSE de 0,62 e o modelo entrega 0,71 em vinhos fora do treino; sem elas, 0,70 e 0,70.
- **Sem vazamento, a busca ajuda, e pouco.** Em validação cruzada aninhada na base sem repetidas (5 dobras x 2, busca nova dentro de cada dobra), a busca ganha do XGBoost padrão nas 10 dobras, por 0,03 de RMSE (0,697 contra 0,726). Prever a média dá 0,880.
- **O arredondamento piora a métrica do curso.** Sem arredondar, o MSE no mesmo teste é 0,392; arredondando, 0,452.
- **O modelo encolhe tudo para perto de 6.** Os vinhos muito bons e muito ruins, que são os que interessam, são os que ele não separa. Com 5 vinhos nota 9 e 30 nota 3 na base inteira, isso não se resolve com hiperparâmetro.
- **O `xgboost-model` que vem no material não é o modelo do notebook.** Tem os hiperparâmetros padrão gravados, erra mais no treino (MSE 0,50) que o modelo do curso no teste e discorda das previsões que o notebook imprime. Com ele, o MSE arredondado seria 0,635.
- **A nuvem não era necessária neste tamanho.** As 28 tentativas levam uns 20 segundos local; no SageMaker levaram 7 minutos e meio, quase tudo subindo contêiner, a uns 10 a 20 centavos de dólar em instância (US$ 0,23 por hora a `ml.m5.xlarge`, preço da Price List API usada no [projeto 1](../01-architecture-budget)).

![Viés da busca](figures/search-bias.png)

![Validação aninhada](figures/nested-validation.png)

## Como abri o modelo do curso

O `xgboost-model` é um pickle do Python. Abrir pickle com `pickle.load` executa código, então não abri. O pickle só referencia `xgboost.core.Booster` e `bytearray` e guarda os bytes do modelo; li os opcodes com `pickletools` e tirei os bytes sem executar nada. O formato é o de serialização do XGBoost 1.x, que a versão 3 não lê mais, então converti para JSON num ambiente separado com o XGBoost 1.7. O resultado está em `course-model/xgboost-course.json`.

## Arquivos

| arquivo | conteúdo |
|---|---|
| [hpo-xgboost-wine.ipynb](hpo-xgboost-wine.ipynb) | o projeto: dados, reprodução do curso, modelo do material, vazamento, busca local, viés da busca, validação aninhada, erros por nota |
| [wine.py](wine.py) | leitura, repetidas, divisão e preparo do curso, XGBoost com os nomes do SageMaker, métricas, busca com Optuna, experimento do viés e validação aninhada |
| [sagemaker_hpo.py](sagemaker_hpo.py) | o mesmo fluxo no SageMaker (SDK 2.x): CSV no S3 sem cabeçalho, `HyperparameterTuner` com as faixas do curso em Spot, endpoint serverless apagado no fim. Não executado na AWS; conferi com o SDK 2.257 que o estimador e o tuner montam com esses argumentos (imagem `sagemaker-xgboost:1.7-1`, faixas e objetivo iguais aos do curso) |
| [test_wine.py](test_wine.py) | contagem de repetidas, cópias na divisão do curso, divisão limpa, preparo compatível com o modelo salvo, métricas, tradução dos hiperparâmetros, espaço da busca, formato do CSV do SageMaker |
| `data/` | as duas bases da UCI (CC BY 4.0) |
| `course-model/xgboost-course.json` | o modelo que veio no material, convertido |

## Limites

- A busca local usa o XGBoost 3 com `tree_method="hist"`; o contêiner do curso usa o XGBoost 1.2. A reprodução bate na média (0,452 contra 0,456), mas não linha a linha.
- O Optuna e o tuner do SageMaker são ambos bayesianos, mas não são o mesmo algoritmo, então as 28 tentativas não sorteiam os mesmos pontos.
- O custo do SageMaker é estimado: o tempo faturado de cada job não aparece no notebook do curso, só o tempo total de relógio.
