# Projeto 6: AutoML para churn, do SageMaker Autopilot para a máquina local

[English](README.md) · **Português**

No curso, 4.000 clientes de uma operadora vão para o SageMaker Autopilot com limite de 20 candidatos. O job leva 34 minutos, escolhe um XGBoost com F1 de 0,927 na validação e o modelo vai para um endpoint `ml.m5.2xlarge`. Nos 1.000 clientes de teste, o resultado é 93,2% de acurácia e F1 de 0,933.

Eu não uso conta na AWS, então rodei local o que o Autopilot fez por dentro neste caso: uma busca bayesiana de hiperparâmetros do XGBoost (Optuna), nas faixas que o próprio job recomendou no notebook de candidatos que ele gerou, com F1 médio em 5 dobras. O fluxo para a AWS está em [`sagemaker_autopilot.py`](sagemaker_autopilot.py), com boto3, **não executado**.

![AutoML x XGBoost padrão](figures/automl-vs-default.png)

O que eu encontrei:

- **O XGBoost padrão empata com o Autopilot.** Sem ajuste nenhum, na mesma divisão do curso, ele dá F1 de 0,941 no teste, contra 0,933 do Autopilot. Com 1.000 clientes de teste, o intervalo de 95% do F1 vai de 0,925 a 0,955, então os dois são a mesma coisa.
- **A busca nas faixas do Autopilot muda o F1 na terceira casa.** Com 20 tentativas e 5 dobras, o melhor XGBoost dá 0,940 no teste. Em 5 dobras repetidas 5 vezes na base inteira, ganha do padrão por 0,0015 de F1 em média, em 15 de 25 dobras. A regressão logística fica em 0,878.
- **A base não é a que a página do curso cita.** A página fala do Telco Customer Churn do Kaggle; as colunas são as do arquivo de churn dos exemplos da AWS (`datasets/tabular/synthetic/churn.txt`), que o exemplo de Autopilot da própria AWS descreve como gerado sinteticamente. O churn é 50%, cada estado tem um código de área só, o telefone é praticamente um identificador (4.999 valores em 5.000 linhas) e a cobrança não acompanha os minutos (correlação de 0,67 de dia e perto de zero à noite).
- **O Autopilot transformou o telefone em texto.** Estado e telefone viraram TF-IDF. Repetindo isso, são 4.213 colunas novas e o F1 vai de 0,941 para 0,943, dentro da incerteza: o modelo fica maior e não ganha nada.
- **O que pesa no modelo não é o que separa sozinho.** Embaralhar `CustServ Calls` derruba o F1 em 0,043 (terceira coluna mais importante), mas sozinha ela tem AUC de 0,51. Os dois planos (internacional e caixa postal) não pesam nada. Isso descreve o gerador sintético, não clientes de verdade.
- **O notebook do curso termina com o endpoint ligado.** Um `ml.m5.2xlarge` custa US$ 0,461 por hora, US$ 336 por mês (Price List API, us-east-1). Para pontuar um teste fixo, o script de nuvem usa batch transform, que só cobra enquanto roda.
- **A listagem de candidatos do curso mostra 10 de 20.** A resposta da API veio com os candidatos 11 a 20 e o código não pede a página seguinte. O script de nuvem pagina.
- **Do job de 34 minutos, 12 foram de treino.** Pelo laço de status do notebook, foram 5 minutos analisando dados, 8 em engenharia de atributos, 12 em busca de modelos e quase 8 juntando relatórios.

![Importância por permutação](figures/importance.png)

## Arquivos

| arquivo | conteúdo |
|---|---|
| [automl-churn.ipynb](automl-churn.ipynb) | o projeto: dados, modelos sem busca, busca nas faixas do Autopilot, comparação em validação cruzada repetida, texto como o Autopilot, importância, custo |
| [churn.py](churn.py) | leitura, conferência, divisão do curso, modelos, busca com Optuna nas faixas do Autopilot, bootstrap, TF-IDF de estado e telefone, importância por permutação |
| [sagemaker_autopilot.py](sagemaker_autopilot.py) | o mesmo fluxo na AWS com boto3: job do Autopilot com F1 explícito e limite de tempo, candidatos com paginação, avaliação por batch transform e modelo apagado no fim. Não executado; os pedidos são conferidos nos testes contra o modelo de serviço do botocore |
| [test_churn.py](test_churn.py) | conferência dos dados, divisão igual à do curso (2.004 e 1.996 no treino, como no relatório do Autopilot), atributos, tradução dos hiperparâmetros, faixas da busca, métricas, pedidos do boto3 e paginação dos candidatos |
| `data/` | a base do curso, compactada |

## Limites

- A busca local cobre só os pipelines de XGBoost. O Autopilot também gerou um com o linear learner e outro com uma rede MLP; os candidatos que o curso mostra são quase todos XGBoost, e o escolhido também.
- O Autopilot usa o XGBoost 1.3 e o pré-processamento dele (imputação, one-hot, escalonamento robusto). Aqui é o XGBoost 3 sobre as colunas numéricas e os dois planos em 0/1.
- O custo do job do Autopilot não foi calculado: o notebook mostra o tempo total, não o de cada job de treino.
- O tempo da busca local (13,5 minutos) foi medido com a máquina ocupada por outros processos; não serve de comparação com os 34 minutos do curso.
