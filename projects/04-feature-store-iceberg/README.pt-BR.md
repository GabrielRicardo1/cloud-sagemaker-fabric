# Projeto 4: feature store com loja offline em Apache Iceberg

[English](README.md) · **Português**

No curso, três tabelas geradas com o Faker (10 mil clientes, 17.001 produtos e 100 mil pedidos) viram três grupos do SageMaker Feature Store, com a loja online ligada e a offline em Apache Iceberg. O notebook ingere os registros, lê um cliente da loja online, lista os grupos e apaga tudo.

Eu não uso conta na AWS, então montei uma feature store local com as regras que a documentação da API descreve: a loja online guarda o registro de `event_time` mais recente de cada id (SQLite), e a offline guarda todo o histórico numa tabela Iceberg de verdade (`pyiceberg`, com Parquet no disco e as colunas `write_time`, `api_invocation_time` e `is_deleted`). O fluxo para a AWS está em [`sagemaker_feature_store.py`](sagemaker_feature_store.py), com boto3, **não executado**.

O curso para na ingestão. A razão de ter uma feature store é a etapa seguinte, montar a base de treino sem usar informação do futuro, e foi isso que eu testei.

![Junção no tempo](figures/point-in-time-join.png)

O que eu encontrei:

- **O rótulo dos pedidos não tem sinal nenhum, e isso serve de teste.** Todas as colunas dão AUC de 0,50 para `novo_pedido`, dentro do que notas sorteadas dão (0,496 a 0,504). Qualquer AUC acima disso na base de treino é vazamento.
- **A feature de histórico só parece boa quando vê o próprio pedido.** Criei um grupo `historico` com uma versão nova do cliente a cada pedido (quantos pedidos fez e que fração foi `novo_pedido`), 99.911 versões. Lida da loja online, a taxa dá AUC de 0,69; numa junção no tempo com `<=`, 0,81; com `<`, 0,50. Com `<=`, o pedido recebe a versão do mesmo instante, que já contou o rótulo dele.
- **Validar com a feature errada promete um modelo que não existe.** Um XGBoost treinado nos primeiros 80% dos pedidos com a taxa lida da loja online mostra AUC de 0,69 nos 20% finais. Com a feature que a loja online teria na hora de prever (só pedidos anteriores), o mesmo modelo dá 0,50.
- **Escrever aos poucos deixa a tabela Iceberg lenta e pesada.** A documentação diz que o `PutRecord` chega à offline em lotes de até 15 minutos, cada um com um commit na tabela. Gravando as mesmas 99.911 versões em 300 lotes em vez de 1, a leitura da tabela inteira passa de 0,05 s para 2,8 s, e os metadados chegam a 38 MB para 1,5 MB de dados.
- **Compactar resolve a leitura, não o disco.** Reescrita num arquivo só, a tabela volta a ser lida em 0,03 s, mas os snapshots antigos continuam lá (é por eles que a viagem no tempo funciona). Para liberar espaço é preciso expirar os snapshots e apagar os arquivos órfãos, e a viagem no tempo antes do corte acaba.
- **A célula de exclusão do curso apaga todos os grupos da conta.** Ela lista os grupos sem filtro e apaga o que vier, de qualquer projeto, e só a primeira página da listagem. O script de nuvem lista com paginação, filtra pelo prefixo e apaga só os grupos da própria execução.
- **Apagar o grupo não apaga os dados.** Pela documentação do `DeleteFeatureGroup`, o que foi para a loja offline continua no S3 e a tabela continua no Glue. O script tem uma opção para limpar os dois.
- **131 clientes não têm faixa de idade marcada.** Com as faixas em colunas 0/1, idade desconhecida vira "nenhuma faixa" sem aviso.
- **O `event_time` dos dados é a hora em que o script gerou cada linha.** Os 100 mil pedidos caem em 6,4 segundos. Numa feature store é esse campo que decide o que é mais recente e o que é histórico.
- **O custo é de centavos.** Os 127 mil registros do curso dão 127 mil unidades de escrita, US$ 0,16 a US$ 1,25 por milhão (Price List API, a mesma fonte do [projeto 1](../01-architecture-budget)).

![Um cliente, pedido a pedido](figures/one-customer.png)

![Arquivos pequenos](figures/small-files.png)

## Como a feature store local funciona

```mermaid
flowchart LR
    df[DataFrame] -->|ingerir| r{event_time maior<br>que o guardado?}
    r -->|sim| on[(loja online<br>SQLite, 1 linha por id)]
    r -->|sempre| off[(loja offline<br>tabela Iceberg, histórico inteiro)]
    on -->|obter| p[previsão]
    off -->|junção no tempo<br>DuckDB| t[base de treino]
```

A regra da online é a da `PutRecord`: o registro novo só substitui o guardado se o `event_time` for maior; senão é histórico e vai só para a offline. A junção no tempo é uma consulta SQL (`point_in_time_sql`) que roda no DuckDB local e é a mesma que o script de nuvem manda para o Athena. Ela compara o `event_time` como texto, o que funciona porque todos estão no formato ISO com milissegundos.

## Arquivos

| arquivo | conteúdo |
|---|---|
| [feature-store-iceberg.ipynb](feature-store-iceberg.ipynb) | o projeto: dados, fluxo do curso, online x offline, junção no tempo, arquivos pequenos e compactação, custo |
| [store.py](store.py) | a feature store local: definições de feature com as regras da API, loja online, loja offline em Iceberg, compactação e expiração de snapshots |
| [analysis.py](analysis.py) | leitura e conferência dos dados, grupo de histórico, AUC e o teste de validação x produção |
| [sagemaker_feature_store.py](sagemaker_feature_store.py) | o mesmo fluxo na AWS com boto3: grupos com offline em Iceberg, `PutRecord` em paralelo, base de treino no Athena e exclusão só dos grupos da execução. Não executado; os pedidos para a API são conferidos nos testes contra o modelo de serviço do botocore |
| [test_feature_store.py](test_feature_store.py) | regras de nome e tipo, regra do `event_time` na online, exclusão que deixa a offline, junção `<` e `<=`, junção igual ao `merge_asof` do pandas, compactação sem perder linhas, pedidos do boto3, paginação e filtro da exclusão |
| `data/` | as três tabelas do curso, compactadas |

## Limites

- Nada rodou na AWS. A loja local segue as regras escritas na documentação da API, mas não reproduz o que não está escrito ali, como a durabilidade, o tempo exato de réplica para a offline e a forma como o SageMaker organiza os arquivos no S3.
- O tempo de leitura foi medido no disco local. No S3 cada arquivo é uma requisição, então o custo de muitos arquivos pequenos tende a ser maior, mas não medi.
- O `pyiceberg` não compacta sozinho: a compactação aqui reescreve a tabela inteira, e a expiração de snapshots não apaga os arquivos. No Athena, `OPTIMIZE ... REWRITE DATA USING BIN_PACK` e `VACUUM` fazem esse papel.
- O grupo `historico` e o registro de correção do cliente C1 são meus, não do curso. O rótulo e os pedidos são os do curso.
