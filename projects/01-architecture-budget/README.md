# Project 1: AWS architecture planning, design and budget

**English** · [Português](README.pt-BR.md)

Three data scenarios on AWS: the sales dashboard of an e-commerce store, real-time sales forecasting for a retail chain, and a corpus for fine-tuning an LLM alongside a RAG chatbot. For each one: the need, the requirements, the solution design, the services chosen and the monthly cost.

In the course the estimates are put together by hand in the AWS Calculator. Here they come from code:

- prices come from the public AWS [Price List API](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/index.json), which requires no account, with the SKU and publication date of each item, for Virginia (us-east-1) and São Paulo (sa-east-1), plus the SageMaker Savings Plan rates;
- each scenario is a list of assumptions in [`scenarios.json`](scenarios.json), and every cost line is price x a product of assumptions;
- the same math runs in Python and in JavaScript, in a **[calculator](https://gabrielricardo1.github.io/cloud-sagemaker-fabric/projects/01-architecture-budget/calculator/)** where you can change any assumption, the region, the commitment and the exchange rate (a test checks that both give the same result).

![Cost breakdown in the three scenarios](figures/cost-by-layer.png)

What came out of it:

- In the small scenario, 88% of the bill is QuickSight licenses. Compute and storage together stay under $40 a month; each additional dashboard author costs as much as scanning 8 TB in Athena.
- In the medium scenario, nothing dominates on its own. Redshift Serverless and QuickSight take 55%, the real-time endpoint 22%. Doubling Redshift usage hours weighs more (+26%) than doubling the endpoint (+22%).
- In the large scenario, the GPU endpoint is 80% of the cost. Two `ml.g5.48xlarge` running all month come to $29,726, more than processing the 80 TB and the fine-tuning combined.
- Bedrock covers the large scenario for 24 times less. The same Llama 3.3 70B billed per token costs $1,253 a month at the scenario's volume; the whole architecture drops from $37.2 thousand to $8.7 thousand. For the self-hosted endpoint to break even, each instance would have to serve about 7,900 tokens per second, nonstop, 24 hours a day. Since the endpoint scales by instance, growing the volume does not move that point: only the fine-tuned model would justify the endpoint.
- São Paulo is not uniformly more expensive. Kinesis costs twice as much, SageMaker 60% to 70% more, QuickSight and Lambda the same. That is why the small scenario goes up 7% in São Paulo and the large one goes up 70%. And Llama 3.3 70B on Bedrock is not sold in São Paulo.
- A 3-year Savings Plan on SageMaker cuts 15% from the medium scenario and 39% from the large one.

![Self-hosted endpoint vs Bedrock](figures/endpoint-vs-bedrock.png)

## Scenario 1: sales dashboard for an e-commerce store

A store with 150 thousand orders a month and an existing PostgreSQL database. A daily dashboard for leadership, 4 analysts who build it and 40 managers who view it. Data from the previous day is enough.

```mermaid
flowchart LR
    PG[(Store<br>PostgreSQL)] -->|once a night| GJ[Glue job]
    GJ --> S3[(S3<br>Parquet by date)]
    CR[Glue crawler] -.catalog.-> S3
    S3 --> AT[Athena]
    AT --> QS[QuickSight<br>SPICE]
    QS --> U[4 authors<br>40 readers]
    SM[Secrets Manager] -.credentials.-> GJ
```

Left out on purpose: Redshift (200 GB does not call for a data warehouse), EMR (the volume fits in a small Glue job) and streaming (the requirement is D-1). Managers read from SPICE, QuickSight's in-memory store, so opening a dashboard does not trigger a query in Athena.

**$331 per month, $0.0022 per order.**

## Scenario 2: real-time sales forecasting for a retail chain

400 stores, about 6 million sales a day streamed in. A demand model by store and product answers the replenishment systems through an API and is retrained every week. Four data scientists, analysts on Redshift, dashboards for management.

```mermaid
flowchart LR
    PDV[Store checkouts] --> KDS[Kinesis Data Streams]
    KDS --> LB[Lambda<br>recent features]
    KDS --> FH[Firehose<br>Parquet]
    FH --> S3[(S3)]
    S3 --> GL[Glue<br>daily features]
    GL --> TR[SageMaker<br>weekly retraining]
    TR --> EP[Endpoint<br>2 instances in 2 zones]
    LB --> EP
    EP --> API[API Gateway] --> REP[Replenishment system]
    S3 --> RS[Redshift Serverless] --> QS[QuickSight]
```

The hot path (events to forecast) is separate from the cold one (analytics). The "real time" part itself, Kinesis, Firehose, Lambda, API and endpoint, costs about $420 a month, 27% of the total. The endpoint is a fixed cost: only a Savings Plan or swapping online forecasting for batch forecasting shrinks that piece.

**$1,550 per month, $0.10 per thousand forecasts served.**

## Scenario 3: corpus for fine-tuning an LLM and a RAG chatbot

80 TB of documents, contracts and customer service records become a corpus for fine-tuning (LoRA) an open 70-billion-parameter model, and a chatbot answers customers with RAG. 30 thousand active users, 20 conversations a month each, 2,500 input tokens and 400 output tokens per conversation.

```mermaid
flowchart LR
    BR[(S3 Glacier IR<br>60 TB raw)] --> EMR[EMR Serverless<br>cleaning and deduplication]
    EMR --> S3[(S3 Standard<br>28 TB corpus)]
    S3 --> FT[SageMaker<br>LoRA on 2x p4d.24xlarge]
    S3 --> EMB[SageMaker<br>batch embeddings]
    EMB --> OS[OpenSearch Serverless<br>vector index]
    FT --> EP[Endpoint<br>2x g5.48xlarge]
    U[Customers] --> API[API Gateway] --> LB[Lambda<br>RAG orchestration]
    LB --> OS
    LB --> EP
    LB -.alternative.-> BD[Bedrock<br>Llama 3.3 70B]
```

The old raw data sits in Glacier Instant Retrieval, 83% cheaper than Standard and still readable in milliseconds. Spark runs on EMR Serverless, billed per vCPU-hour used, with no idle cluster. The `ml.g5.48xlarge` instances have 192 GB of GPU memory, enough for the 70B model in 16 bits.

**$37,214 per month with a self-hosted endpoint, $8,741 with Bedrock.** The recommendation that comes out of the budget: start with RAG on the base model in Bedrock, measure the quality, and only pay for fine-tuning and an endpoint if the difference is worth $28 thousand a month.

## Which assumptions weigh the most

Every cloud estimate comes before real usage. Doubling and halving each assumption, one at a time, shows where the budget can go badly wrong. In none of the three scenarios is data volume among the assumptions that weigh the most.

![Sensitivity](figures/sensitivity.png)

## Files

| file | contents |
|---|---|
| [architecture-budget.ipynb](architecture-budget.ipynb) | the three scenarios, comparison across regions and commitments, endpoint vs Bedrock, sensitivity and cost per unit |
| [prices.py](prices.py) | downloads the Price List API offers, finds each SKU by its `usagetype`, reads the Savings Plan rates and the exchange rate |
| [scenarios.json](scenarios.json) | assumptions and cost lines of the three scenarios (read by Python and by the calculator) |
| [budget.py](budget.py) | tiered pricing, line-by-line budget, sensitivity, breakeven point and breakeven throughput |
| [calculator/](calculator/) | `cost.js` (the same math in JavaScript), `template.html` and the generated page `index.html` |
| [build_calculator.py](build_calculator.py) | embeds prices, scenarios and `cost.js` into `index.html`, which opens without a server |
| [test_budget.py](test_budget.py) | tiers, SKU extraction, savings plan, items not sold in the region, breakeven and the JS calculator against Python |
| `data/aws_prices.json` | the slice of prices used everywhere (36 items, 2 regions) |

To update the prices: `python prices.py --download` and then `python build_calculator.py`. The full offer files go to `data/raw/`, outside git.

The calculator is also available in English: the PT-BR | EN switch at the top changes the language and saves the choice in the browser. The texts live in `calculator/i18n/` (the scenario texts in `data.en.js`), and `node --test calculator/` checks the translations and whether `index.html` was built from the current `template.html`.

## Limitations

- List prices, before taxes, without the free tier and without negotiated discounts. Transfer between zones and between services was left out, except internet egress in scenario 3.
- The Savings Plan was applied to all SageMaker usage, which assumes a commitment sized to usage.
- The Spot Training price in the AWS file is the same as on demand (the discount only shows up on the bill), so Spot was not included.
- The QuickSight author license in the API is Author Pro ($40). The exchange rate is the Central Bank of Brazil's PTAX; when the BCB API does not answer, the ECB reference rate is used instead, and the source is recorded in the JSON.
- The Bedrock cost is for the base model. Using the fine-tuned model on Bedrock requires custom model import, which is billed separately and was left out.
