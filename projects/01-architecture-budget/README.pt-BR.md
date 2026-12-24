# Projeto 1: planejamento, design e orçamento de arquitetura na AWS

[English](README.md) · **Português**

Três cenários de dados na AWS: o painel de vendas de um e-commerce, a previsão de vendas em tempo real de uma rede de varejo e o corpus para ajuste fino de um LLM com um chatbot de RAG. Para cada um: necessidade, requisitos, desenho da solução, serviços escolhidos e custo mensal.

No curso as estimativas são montadas à mão na AWS Calculator. Aqui elas saem de código:

- os preços vêm da [Price List API](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/index.json) pública da AWS, que não exige conta, com SKU e data de publicação de cada item, para a Virgínia (us-east-1) e São Paulo (sa-east-1), mais as taxas de Savings Plan do SageMaker;
- cada cenário é uma lista de premissas em [`scenarios.json`](scenarios.json), e toda linha de custo é preço x produto de premissas;
- a mesma conta roda em Python e em JavaScript, numa **[calculadora](https://gabrielricardo1.github.io/cloud-sagemaker-fabric/projects/01-architecture-budget/calculator/)** em que dá para trocar qualquer premissa, a região, o compromisso e o câmbio (um teste confere que as duas dão o mesmo resultado).

![Composição do custo nos três cenários](figures/cost-by-layer.png)

O que saiu:

- **No cenário pequeno, 88% da conta é licença do QuickSight.** Computação e armazenamento juntos ficam abaixo de US$ 40 por mês; cada autor de painel a mais custa o mesmo que ler 8 TB no Athena.
- **No médio, nada domina sozinho.** O Redshift Serverless e o QuickSight levam 55%, o endpoint em tempo real 22%. Dobrar as horas de uso do Redshift pesa mais (+26%) do que dobrar o endpoint (+22%).
- **No grande, o endpoint de GPU é 80% do custo.** Duas `ml.g5.48xlarge` ligadas o mês inteiro saem por US$ 29.726, mais que o processamento dos 80 TB e o ajuste fino juntos.
- **O Bedrock resolve o cenário grande por 24 vezes menos.** O mesmo Llama 3.3 70B cobrado por token custa US$ 1.253 por mês no volume do cenário; a arquitetura inteira cai de US$ 37,2 mil para US$ 8,7 mil. Para o endpoint próprio empatar, cada instância teria que servir cerca de 7.900 tokens por segundo, sem parar, 24 horas por dia. Como o endpoint escala por instância, crescer o volume não muda esse ponto: o que justificaria o endpoint é o modelo ajustado, não a escala.
- **São Paulo não é uniformemente mais cara.** Kinesis custa o dobro, SageMaker 60% a 70% mais, QuickSight e Lambda o mesmo. Por isso o cenário pequeno sobe 7% em São Paulo e o grande sobe 70%. E o Llama 3.3 70B no Bedrock não é vendido em São Paulo.
- **Savings Plan de 3 anos** no SageMaker corta 15% do cenário médio e 39% do grande.

![Endpoint próprio contra Bedrock](figures/endpoint-vs-bedrock.png)

## Cenário 1: dashboard de vendas de um e-commerce

Loja com 150 mil pedidos por mês e um PostgreSQL que já existe. Painel diário para a diretoria, 4 analistas que montam e 40 gestores que consultam. Dado do dia anterior basta.

```mermaid
flowchart LR
    PG[(PostgreSQL<br>da loja)] -->|1x por noite| GJ[Glue job]
    GJ --> S3[(S3<br>Parquet por data)]
    CR[Glue crawler] -.catálogo.-> S3
    S3 --> AT[Athena]
    AT --> QS[QuickSight<br>SPICE]
    QS --> U[4 autores<br>40 leitores]
    SM[Secrets Manager] -.credenciais.-> GJ
```

Ficaram de fora de propósito: Redshift (200 GB não pedem data warehouse), EMR (o volume cabe num job pequeno do Glue) e streaming (o requisito é D-1). Os gestores leem do SPICE, a memória do QuickSight, então abrir painel não dispara consulta no Athena.

**US$ 331 por mês, US$ 0,0022 por pedido.**

## Cenário 2: previsão de vendas em tempo real para uma rede de varejo

400 lojas, cerca de 6 milhões de vendas por dia em streaming. Um modelo de demanda por loja e produto responde por API aos sistemas de reposição e é retreinado toda semana. Quatro cientistas, analistas no Redshift, painéis para a gestão.

```mermaid
flowchart LR
    PDV[Caixas das lojas] --> KDS[Kinesis Data Streams]
    KDS --> LB[Lambda<br>atributos recentes]
    KDS --> FH[Firehose<br>Parquet]
    FH --> S3[(S3)]
    S3 --> GL[Glue<br>atributos diários]
    GL --> TR[SageMaker<br>retreino semanal]
    TR --> EP[Endpoint<br>2 instâncias em 2 zonas]
    LB --> EP
    EP --> API[API Gateway] --> REP[Sistema de reposição]
    S3 --> RS[Redshift Serverless] --> QS[QuickSight]
```

O caminho quente (eventos até a previsão) é separado do frio (análise). O "tempo real" em si, Kinesis, Firehose, Lambda, API e endpoint, custa uns US$ 420 por mês, 27% do total. O endpoint é custo fixo: só Savings Plan ou trocar a previsão online por previsão em lote reduzem esse pedaço.

**US$ 1.550 por mês, US$ 0,10 por mil previsões servidas.**

## Cenário 3: corpus para ajuste fino de um LLM e chatbot com RAG

80 TB de documentos, contratos e atendimentos viram corpus para o ajuste fino (LoRA) de um modelo aberto de 70 bilhões de parâmetros, e um chatbot responde a clientes com RAG. 30 mil usuários ativos, 20 conversas por mês cada, 2.500 tokens de entrada e 400 de saída por conversa.

```mermaid
flowchart LR
    BR[(S3 Glacier IR<br>60 TB brutos)] --> EMR[EMR Serverless<br>limpeza e deduplicação]
    EMR --> S3[(S3 Standard<br>28 TB corpus)]
    S3 --> FT[SageMaker<br>LoRA em 2x p4d.24xlarge]
    S3 --> EMB[SageMaker<br>embeddings em lote]
    EMB --> OS[OpenSearch Serverless<br>índice vetorial]
    FT --> EP[Endpoint<br>2x g5.48xlarge]
    U[Clientes] --> API[API Gateway] --> LB[Lambda<br>orquestração do RAG]
    LB --> OS
    LB --> EP
    LB -.alternativa.-> BD[Bedrock<br>Llama 3.3 70B]
```

O bruto antigo fica no Glacier Instant Retrieval, 83% mais barato que o Standard e ainda com leitura em milissegundos. O Spark roda no EMR Serverless, cobrado por vCPU-hora usada, sem cluster parado. As `ml.g5.48xlarge` têm 192 GB de memória de GPU, o que basta para o modelo de 70B em 16 bits.

**US$ 37.214 por mês com endpoint próprio, US$ 8.741 com Bedrock.** A recomendação que sai do orçamento: começar com RAG sobre o modelo base no Bedrock, medir a qualidade e só pagar ajuste fino e endpoint se a diferença valer US$ 28 mil por mês.

## Quais premissas mais pesam

Toda estimativa de nuvem vem antes do uso real. Dobrando e dividindo cada premissa, uma de cada vez, dá para ver onde o orçamento pode errar feio. Em nenhum dos três cenários o volume de dados está entre as que mais pesam.

![Sensibilidade](figures/sensitivity.png)

## Arquivos

| arquivo | conteúdo |
|---|---|
| [architecture-budget.ipynb](architecture-budget.ipynb) | os três cenários, comparação entre regiões e compromissos, endpoint contra Bedrock, sensibilidade e custo por unidade |
| [prices.py](prices.py) | baixa as ofertas da Price List API, acha cada SKU pelo `usagetype`, lê as taxas de Savings Plan e o câmbio |
| [scenarios.json](scenarios.json) | premissas e linhas de custo dos três cenários (lido pelo Python e pela calculadora) |
| [budget.py](budget.py) | preço por faixas, orçamento por linha, sensibilidade, ponto de equilíbrio e vazão de equilíbrio |
| [calculator/](calculator/) | `cost.js` (a mesma conta em JavaScript), `template.html` e a página gerada `index.html` |
| [build_calculator.py](build_calculator.py) | embute preços, cenários e `cost.js` no `index.html`, que abre sem servidor |
| [test_budget.py](test_budget.py) | faixas, extração de SKU, savings plan, itens fora da região, equilíbrio e a calculadora em JS contra o Python |
| `data/aws_prices.json` | o recorte dos preços usado em tudo (36 itens, 2 regiões) |

Para atualizar os preços: `python prices.py --download` e depois `python build_calculator.py`. Os arquivos de oferta completos ficam em `data/raw/`, fora do git.

A calculadora também está em inglês: o seletor PT-BR | EN no topo troca o idioma e guarda a escolha no navegador. Os textos ficam em `calculator/i18n/` (os dos cenários em `data.en.js`) e `node --test calculator/` confere as traduções e se o `index.html` foi gerado a partir do `template.html` atual.

## Limites

- Preço de lista, sem impostos, sem camada gratuita e sem desconto negociado. Transferência entre zonas e entre serviços ficou de fora, exceto a saída para a internet no cenário 3.
- O Savings Plan foi aplicado a todo o uso do SageMaker, o que supõe compromisso do tamanho do uso.
- O preço de Spot Training no arquivo da AWS é igual ao sob demanda (o desconto só aparece na fatura), então o Spot não entrou.
- A licença de autor do QuickSight na API é a Author Pro (US$ 40). O câmbio é a PTAX do Banco Central; quando a API do BCB não responde, entra a taxa de referência do BCE, e a fonte fica registrada no JSON.
- O custo do Bedrock é o do modelo base. Usar o modelo ajustado no Bedrock exige importação de modelo customizado, que tem cobrança própria e ficou fora.
