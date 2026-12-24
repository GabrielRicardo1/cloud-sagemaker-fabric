# Data science na nuvem com SageMaker e Microsoft Fabric

[![testes](https://github.com/GabrielRicardo1/cloud-sagemaker-fabric/actions/workflows/testes.yml/badge.svg)](https://github.com/GabrielRicardo1/cloud-sagemaker-fabric/actions/workflows/testes.yml)

Anotações e projetos do curso Cloud Computing Data Science (com Amazon SageMaker e Microsoft Fabric), um dos seis da Formação Cientista de Dados 4.0 da Data Science Academy.

Mesmo método dos outros cursos, agora com treino e deploy na nuvem. Nenhum projeto depende de conta na nuvem para ser conferido: os preços vêm da API pública da AWS, e o que o curso roda no SageMaker ou no Fabric tem uma versão que roda local, com o código de nuvem ao lado.

## Projetos

| # | projeto | técnicas | o que saiu dele |
|---|---|---|---|
| 1 | [Planejamento, design e orçamento de arquitetura](projetos/01-orcamento-arquitetura) | Price List API, preço por faixa, Savings Plans, S3, Glue, Athena, QuickSight, Kinesis, SageMaker, Redshift Serverless, EMR Serverless, OpenSearch, Bedrock, análise de sensibilidade | Três cenários orçados com preços reais da AWS e uma [calculadora](https://gabrielricardo1.github.io/cloud-sagemaker-fabric/projetos/01-orcamento-arquitetura/calculadora/) para mudar qualquer premissa. No pequeno, 88% é licença de BI; no grande, 80% é o endpoint de GPU, e o mesmo Llama 70B no Bedrock sai 24 vezes mais barato no volume do cenário. Para o endpoint empatar, cada instância teria que servir 7.900 tokens por segundo sem parar. |
| 2 | [Busca de hiperparâmetros de um XGBoost](projetos/02-hpo-xgboost-vinho) | XGBoost, busca bayesiana (Optuna no lugar do HyperparameterTuner), validação cruzada aninhada, vazamento por linhas repetidas, leitura segura de pickle | Os 28 jobs de busca do curso no SageMaker não ganham do XGBoost padrão (MSE 0,452 contra 0,451). 26% do teste é cópia exata do treino, e a validação com cópias faz a busca escolher a árvore mais funda e prometer RMSE de 0,62 quando o erro real é 0,71. Sem vazamento, a busca ganha do padrão por 0,03. O modelo que vem no material não é o do notebook. |
| 3 | [Limpeza de dados com SageMaker Processing e Docker](projetos/03-limpeza-processing) | SageMaker Processing via boto3, IAM, S3, Docker, moto, contrato /opt/ml/processing, imputação | O job roda local e no CI com o mesmo arranjo de pastas que o SageMaker monta no container, e a preparação da conta é testada contra uma AWS simulada. Testando apareceram duas falhas do script de configuração do curso: o bucket não é criado em us-east-1, e uma execução interrompida deixa a role sem permissão. O job custaria menos de meio centavo de dólar; o que pesa é esperar a instância subir. |
| 4 | [Feature store com loja offline em Apache Iceberg](projetos/04-feature-store-iceberg) | SageMaker Feature Store via boto3, loja online e offline, Apache Iceberg (pyiceberg), snapshots e compactação, junção no tempo em SQL (DuckDB local, Athena na nuvem) | Uma feature store local com as regras da API do SageMaker. Com um rótulo que nada prevê (AUC 0,50 em todas as colunas), a feature de histórico dá AUC de 0,69 lida da loja online e 0,81 numa junção com `<=`; só a junção com `<` dá os 0,50 reais. Gravada em 300 lotes, a tabela Iceberg fica dezenas de vezes mais lenta de ler e com 38 MB de metadados para 1,5 MB de dados. A exclusão do curso apaga todos os grupos da conta e deixa os dados no S3. |
| 5 | [LightGBM do JumpStart para um portfólio](projetos/05-lightgbm-portfolio) | SageMaker JumpStart (LightGBM), ajuste automático de modelo (AMT), endpoint, Optuna, regressão linear com janela móvel, retornos da B3 (COTAHIST), Price List API | Os CSVs de "retornos dos ativos" do curso são o MNIST: reconstruídos a partir do MNIST público, saem com o mesmo SHA-256. O "modelo pré-treinado" é um JSON de 240 bytes, e a busca do curso, com no máximo 30 rodadas, fica entre 95,0% e 96,3% de acurácia, abaixo dos 97,2% do padrão sem busca. Com retornos reais de 58 ações da B3, a regressão linear acompanha o Ibovespa com R² de 0,98, e o LightGBM não sai da faixa vista no treino: erra 9 p.p. em 12/03/2020. |
| 6 | [AutoML para churn com SageMaker Autopilot](projetos/06-automl-churn) | Autopilot via boto3, busca bayesiana nas faixas do Autopilot (Optuna), validação cruzada repetida, bootstrap, importância por permutação, batch transform | Um XGBoost sem ajuste, treinado em segundos, dá F1 de 0,941 no teste em que o Autopilot deu 0,933 depois de 34 minutos; a busca nas faixas do Autopilot muda o F1 na terceira casa. A base não é a do Kaggle que a página cita, e sim o arquivo sintético de churn dos exemplos da AWS. O notebook do curso lista 10 dos 20 candidatos e termina com um endpoint de US$ 336 por mês ligado. |
| 8 | [Pipeline bronze, silver e gold no Microsoft Fabric](projetos/08-pipeline-fabric-medalhao) | Lakehouse, Delta Lake (delta-rs), MERGE, viagem no tempo, arquitetura medalhão, Data Factory (pipeline com notebooks, parâmetros, retry e concorrência 1), SQL analytics endpoint (T-SQL, DuckDB local), carga incremental por marca d'água na API do USGS | Agendado como está, o pipeline do curso acrescenta os mesmos eventos a cada execução: em 7 execuções diárias a gold tem 13.426 linhas para 1.918 terremotos, e uma falha da API passa como sucesso. Gravei duas horas de chamadas reais a cada 15 minutos: no meio delas o USGS juntou dois ids do mesmo tremor, que a gold do curso contou duas vezes. A versão incremental com MERGE bateu com a conferência (265 eventos, nenhuma repetição, nenhuma versão velha). 27% dos eventos ainda recebem atualização depois de 30 dias. |
| 9 | [Dataflow Gen2 e painel do Power BI](projetos/09-dataflow-powerbi) | Dataflow Gen2, Power Query M, DAX (ALLSELECTED, RANKX), gateway de dados local, API REST do Fabric (refresh e agenda), painel HTML com filtro cruzado, simulação e bootstrap | A consulta do Dataflow escrita em M e executada em pandas, e o relatório num [painel](https://gabrielricardo1.github.io/cloud-sagemaker-fabric/projetos/09-dataflow-powerbi/painel/) em PT-BR e EN com as contas testadas contra o Python. A planilha do curso é sorteio: o preço por unidade é uniforme entre R$ 10 e R$ 1.000 em qualquer produto (a mesma calça sai de R$ 21 a R$ 994). Roupas lidera com 26,5% do valor, mas com as cinco categorias com a mesma chance o sorteio dá uma líder desse tamanho em 51% das vezes. A dispersão do relatório do curso desenha um ponto só. |
| 10 | [Pipeline de ML com MLflow no Microsoft Fabric](projetos/10-mlflow-fabric-diabetes) | MLflow (experimentos, assinatura, registro de modelos), PREDICT do Fabric, PySpark, Azure Open Datasets, divisões repetidas, curva de profundidade | A árvore do curso não ganha da regressão linear em nenhuma de 500 divisões treino/teste, mas a divisão da aula está entre as 5% piores para a linear (R² 0,39 contra 0,48 na média) e faz parecer que ela também tem overfitting. Sem semente, a árvore dá R² de teste entre 0,08 e 0,14 conforme a execução, e IMC com um exame de sangue sozinhos chegam a 92% do R² do modelo completo. Com o MLflow 3.14 em diante, o `log_model` do curso quebra na árvore, e sem assinatura o modelo não entra no PREDICT do Fabric. |

![Composição do custo nos três cenários do projeto 1](projetos/01-orcamento-arquitetura/figuras/custo-por-camada.png)

![Viés da busca de hiperparâmetros no projeto 2](projetos/02-hpo-xgboost-vinho/figuras/vies-da-busca.png)

![Junção no tempo no projeto 4](projetos/04-feature-store-iceberg/figuras/juncao-no-tempo.png)

![Retorno do Ibovespa previsto pela regressão e pelo LightGBM no projeto 5](projetos/05-lightgbm-portfolio/figuras/ibov-previsto.png)

![Agendamento do pipeline no projeto 8](projetos/08-pipeline-fabric-medalhao/figuras/agendamento.png)

![Fatia de cada categoria e loja contra a faixa do sorteio no projeto 9](projetos/09-dataflow-powerbi/figuras/fatias-e-sorteio.png)

![R² de teste em 500 divisões no projeto 10](projetos/10-mlflow-fabric-diabetes/figuras/r2-por-divisao.png)

## Como rodar

```
python -m venv .venv
.venv\Scripts\activate           # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-nuvem.txt   # só para a parte que roda na AWS
python -m pytest
jupyter lab
```
