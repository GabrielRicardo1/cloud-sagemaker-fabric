# Projeto 5: LightGBM no SageMaker para prever o retorno de um portfólio

[English](README.md) · **Português**

O pedido do curso: o setor de finanças tem o histórico dos retornos de cada ativo de um portfólio e o retorno do portfólio, que foi de 0 a 9% ao longo dos anos, e a diretoria quer saber em 48 horas se dá para construir um modelo que receba os retornos dos ativos e preveja o do portfólio. A aula usa o LightGBM "pré-treinado" do SageMaker JumpStart, com ajuste fino, busca de hiperparâmetros (AMT) e um endpoint, chega a 95,28% de acurácia e responde que sim.

O curso pede para não executar, porque as instâncias não são gratuitas. Rodei na máquina o que o SageMaker faria, com o script de treino lido do bucket público do JumpStart. O código de nuvem está em [`sagemaker_jumpstart.py`](sagemaker_jumpstart.py), **não executado**.

![As primeiras linhas do teste do curso](figures/course-portfolio.png)

## O que saiu

- **Os dados do portfólio são o MNIST.** As 784 colunas de "retornos dos ativos" são os pixels de imagens 28 x 28, e o "retorno do portfólio" de 0 a 9 é o dígito desenhado. Os CSVs do material são as 50.000 primeiras imagens de treino e as 10.000 de teste do MNIST, com cada pixel dividido por 256: reconstruí os dois a partir do MNIST público e eles saem com o mesmo SHA-256 dos arquivos do curso. Os 95% dizem que um LightGBM reconhece dígitos; sobre portfólio, não dizem nada.
- **O "modelo pré-treinado" é um JSON de 240 bytes.** O artefato do `lightgbm-classification-model` só contém `{"problem_type": "multi-class classification"}`. O script de treino do JumpStart só usa o modelo de entrada como ponto de partida se ele tiver um `__models_info__.json` dizendo que já foi treinado; não tem, então o treino começa do zero. Não há transferência de aprendizado.
- **A busca de hiperparâmetros piorou o modelo.** As faixas do curso deixam `num_boost_round` entre 2 e 30, contra as 500 rodadas do treino padrão que o próprio curso define. Refazendo a busca local (10 tentativas, 3 sementes) a acurácia fica entre 95,0% e 96,3%, em linha com os 95,28% da aula, e a melhor tentativa de cada busca fica com 18 a 27 rodadas, perto do teto. Sem busca nenhuma, o padrão do curso dá 97,2%; com taxa de aprendizado 0,1 e parada antecipada, 97,9%.
- **Com dado de mercado, o problema é uma conta, e uma árvore erra a conta.** Numa carteira de 58 ações da B3 com pesos conhecidos, o retorno do dia é a soma dos retornos ponderados: a regressão linear recupera os pesos com erro de 1e-16. O LightGBM, treinado de 2014 a 2019, erra 0,61 p.p. por dia em média quadrática de 2020 a 2026 e 12,4 p.p. no pregão de 26/10/2026, quando o Ibovespa caiu 13,88%.
- **No Ibovespa, a árvore não sai da faixa que viu no treino.** De 2014 a 2019 o índice variou de -8,8% a +6,6% num dia; de 2020 em diante, 10 pregões ficaram fora disso. A regressão linear reestimada a cada trimestre tem RMSE de 0,20 p.p. e R² de 0,98; o LightGBM, 0,62 p.p. e 0,84, com 9,0 p.p. de erro em 12/03/2020.
- **O risco de custo é o endpoint, não o treino.** A busca do curso levou 6 min 58 s com até 2 treinos em paralelo: no máximo US$ 0,05 de `ml.m5.xlarge`. O endpoint custa US$ 0,23 por hora; esquecido ligado por 30 dias, US$ 166. O notebook do curso só o apaga na última célula.

![A busca do curso contra o padrão](figures/course-search.png)

![Previsão do retorno do Ibovespa, de 2020 a 2026](figures/ibov-predicted.png)

## Regressão ou classificação?

As aulas justificam a classificação porque o alvo tem 10 valores inteiros. Para dígitos, é a escolha certa. Para retorno de portfólio, não: retorno é contínuo, metade dos pregões do Ibovespa é de queda, e 4% fica entre 3% e 5%, ordem que uma classificação ignora. Se a empresa conhece os pesos, nem precisa de modelo. Se não conhece, uma regressão linear estima os pesos, porque o retorno de uma carteira é combinação linear dos retornos dos ativos.

"Simular a melhor alocação", como diz o pedido, também não sai deste modelo: ele recebe os retornos do mesmo dia. Escolher pesos exige estimar retorno e risco futuros dos ativos, o que é otimização de carteira.

## O que mudou no código de nuvem

[`sagemaker_jumpstart.py`](sagemaker_jumpstart.py) segue a API do SDK 2.x do curso. Conferi com o SDK 2.257.9 que o estimador e o tuner montam com esses argumentos. As chamadas `retrieve` do JumpStart pedem credencial da AWS, então conferi os URIs de imagem, script e artefato no `specs_v2.1.6.json` do bucket público.

- bucket com o id da conta tirado do STS, em vez de escrito no código;
- validação num canal próprio, com as 10.000 imagens de treino do MNIST que o curso não usa, em vez dos 20% que o script do JumpStart sorteia;
- faixas da busca com 200 a 3.000 rodadas e taxa de aprendizado de 0,01 a 0,3;
- regex da métrica restrito à validação (`val's multi_logloss`). O do curso, `multi_logloss: ([0-9\.]+)`, casa também com a perda de treino que o script imprime na mesma linha. Sem rodar não dá para saber qual das duas o SageMaker leva; com o regex novo não há dúvida;
- endpoint apagado num `finally`.

## Arquivos

| arquivo | o que faz |
|---|---|
| [`lightgbm-portfolio.ipynb`](lightgbm-portfolio.ipynb) | o projeto executado: os dados, o JumpStart por dentro, o treino refeito, custo e a pergunta com dado de mercado |
| [`course_mnist.py`](course_mnist.py) | baixa o MNIST (11 MB), confere o SHA-256 e reconstrói os CSVs do curso; `--channels` grava treino, validação e teste para o SageMaker |
| [`lightgbm_jumpstart.py`](lightgbm_jumpstart.py) | o treino do JumpStart na máquina: mesma divisão, mesmos parâmetros, busca com Optuna nas faixas do curso |
| [`portfolio_returns.py`](portfolio_returns.py) | retornos diários das ações e do Ibovespa, carteira de pesos conhecidos, regressão fixa e em janela, LightGBM |
| [`sagemaker_jumpstart.py`](sagemaker_jumpstart.py) | o fluxo no SageMaker (não executado) |
| [`test_lightgbm_portfolio.py`](test_lightgbm_portfolio.py) | 13 testes: CSV reconstruído igual ao do curso, divisão do JumpStart, F1 micro igual à acurácia, pesos recuperados, árvore presa à faixa do treino |
| `data/daily_prices.csv.gz` | preços ajustados de 81 ações, Ibovespa e dólar, de 2014 a 2026, do [Lastro](https://gabrielricardo1.github.io/lastro/) (a partir do COTAHIST da B3) |
| `data/sagemaker_prices.json` | preços de treino e endpoint da Price List API |

## Como rodar

```
python course_mnist.py         # baixa o MNIST para data/mnist/
python -m pytest
jupyter lab lightgbm-portfolio.ipynb
```

O notebook treina o LightGBM várias vezes nas 40.000 imagens; aqui levou de 15 minutos a meia hora, conforme a máquina.

## Limites

- Nada rodou na AWS. A acurácia de 95,28% da busca no SageMaker é a do notebook do curso; as outras são da reprodução local, com LightGBM 4.7 no lugar do 3.3.3 que o JumpStart instala.
- A busca local usa o TPE do Optuna no lugar do otimizador bayesiano do AMT, com as mesmas faixas e o mesmo número de tentativas.
- O teto de custo da busca sai do tempo de relógio do curso; o tempo cobrado de cada treino não aparece no notebook.
- No Ibovespa, só entram as 58 ações com preço em todos os dias desde 2014, e a carteira teórica do índice tem ações fora dessa lista. Por isso nem a regressão chega a R² de 1.
