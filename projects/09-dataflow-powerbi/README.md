# Project 9: Dataflow Gen2 in Microsoft Fabric and a Power BI dashboard

**English** · [Português](README.pt-BR.md)

In the course, an Excel sales spreadsheet goes into a Fabric Dataflow Gen2 through the on-premises data gateway, is cleaned in Power Query and becomes the table that Power BI Desktop consumes. The report is published to the service, with a scheduled refresh and the lineage visible in the workspace.

I do not have a Fabric tenant (and the company one is out of the question), so the project ended up like this:

- the Dataflow query is written in M in [`fabric/sales.pq`](fabric/sales.pq), and the model measures, in DAX, in [`fabric/measures.dax`](fabric/measures.dax). Both are translations of what runs here and were never executed in the service;
- the same transformation, step by step, runs in pandas in [`sales_flow.py`](sales_flow.py), with tests;
- the on-demand refresh and the schedule through the Fabric REST API are in [`fabric_dataflow_api.py`](fabric_dataflow_api.py), tested against a fake server;
- the report became an HTML **[dashboard](https://gabrielricardo1.github.io/cloud-sagemaker-fabric/projects/09-dataflow-powerbi/dashboard/)**, with a region slicer and cross filtering as in Power BI. The page math is in JavaScript, and a test checks that it gives the same result as the Python code.

The data is synthetic: 100 made-up sales that come with the course material.

![Dashboard with the Nordeste region and Loja A selected](figures/dashboard.png)

What came out of it:

- The spreadsheet is pure random draws. The unit price (value divided by quantity) follows a uniform distribution between R$ 10 and R$ 1,000 (KS test, p = 0.96), with no relation to the product: the same pair of pants sells for anywhere from R$ 21.56 to R$ 994.11 per unit, a tablet from R$ 16.87 to R$ 802.55. The quantity is uniform from 1 to 20, and store and region are independent (chi-square, p = 0.68): every store sells in all five regions.
- The dashboard ranking says nothing. Roupas (clothing) takes 26.5% of the sales value, but in spreadsheets generated the same way, with all five categories equally likely, the leader gets a share that large or larger 51% of the time. Resampling the 100 rows, Roupas comes first in 59% of the resamples. Among the stores, store A bills 2.2 times store B, and random draws produce that gap in 33% of the spreadsheets.
- The "Quantidade x Valor Total" scatter in the course report shows a single point. It receives the two sums with no detail field, so it draws the total of the selection, which moves when the region changes. With the sale as the detail field, the 100 rows show up and, with them, the two lines of the randomly drawn price.
- The .pbix in the material carries no data: it is a connection to the model published in the service. All visuals use implicit sums (`Sum(Dados.Quantidade)`), none uses a measure. Here every number became a named DAX measure.

![Unit price of each sale, by product](figures/price-by-product.png)

![Share of each category and store against the random-draw range](figures/shares-vs-random.png)

## From Excel to the report

```mermaid
flowchart LR
    XL[Dados_Vendas.xlsx<br>local folder] --> GW[On-premises<br>data gateway]
    GW --> DF[Dataflow Gen2<br>M query]
    DF --> ST[(Dataflow staging<br>lakehouse)]
    ST --> SM[Semantic model<br>DAX measures]
    SM --> RP[Power BI<br>report]
    AG[Refresh schedule<br>service account] -.-> DF
```

| stage | in the course | here |
|---|---|---|
| source | spreadsheet in a folder on the gateway machine | `data/Dados_Vendas.xlsx`, checked by SHA-256 in the test |
| transformation | Power Query in the Dataflow Gen2 | `fabric/sales.pq` (written) and `sales_flow.transform` (executed) |
| table | Dataflow staging, read by the Power BI Dataflows connector | pandas DataFrame |
| model | implicit sums in the visuals | `fabric/measures.dax` and `sales_flow.measures` / `group_by` |
| report | .pbix published to the workspace | `dashboard/index.html`, on GitHub Pages |
| refresh | schedule in the service, service account credential on the gateway | `fabric_dataflow_api.py` (written, not executed) |

The M query and the Python code follow the same order: promote the header, trim the texts, convert the numbers, remove what does not convert, require a positive integer quantity and a positive value, and compute the unit price with 4 decimal places, which is what the Power Query Currency type stores. The course spreadsheet passes whole; the notebook shows the rules on a copy with defects (text in the quantity, a quantity of 2.5, an empty store) and the reason each row was dropped.

## Refresh, gateway and service account

What the Fabric documentation said in December 2026, and what made it into the code or the validations:

- The on-demand refresh is a `POST .../dataflows/{id}/jobs/execute/instances`, which returns 202 with the job instance URL in the `Location` header; the schedule is a `POST .../jobs/execute/schedules` with a `Daily`, `Weekly`, `Monthly` or `Cron` configuration. Both APIs are in preview.
- The Dataflow Gen2 scheduled refresh runs up to 48 times a day, and `daily_schedule_body` rejects more times than that. There is also a cap of 300 refreshes in 24 hours, counting the on-demand ones.
- The schedule is paused automatically when everything fails for 72 hours (with at least 6 attempts). That is why the course's service account is worth having: if a regular user's password expires, the refresh stops within three days.
- If one Dataflow query goes through the gateway, all of them do.
- The documentation contradicts itself on service principals. The page for the two APIs above says they are not accepted, while the refresh page says Dataflows Gen2 with CI/CD accept refreshes triggered by a service principal, as long as the gateway is version 3000.334 or later. I kept the user account, which is what the course does.
- Since April 2026 it is no longer possible to create a Dataflow Gen2 without CI/CD and Git integration. The Gen1 to Gen2 migration that the course points to in its bibliography lands directly in that type.

## What changed from the course material

- Explicit DAX measures (quantity, value, sales, average price per unit, average value per sale, share of value with `ALLSELECTED` and rank with `RANKX`) instead of the implicit sums.
- Validation in the query, with a reason for each dropped row, instead of only changing the types.
- A scatter by sale instead of sum against sum, and bars by store instead of the treemap, which is hard to compare. The dashboard switches between value and units; the course report only shows units in the charts.
- The dashboard warns that the data is synthetic, and the notebook measures how much of the ranking is chance.

## Files

| file | what it is |
|---|---|
| [`dataflow-powerbi.ipynb`](dataflow-powerbi.ipynb) | notebook with the query, the generation tests, the ranking simulation and the figures |
| [`sales_flow.py`](sales_flow.py) | the Dataflow query and the measures in pandas |
| [`sales_analysis.py`](sales_analysis.py) | generation tests, simulation of randomly drawn spreadsheets and resampling |
| [`fabric/sales.pq`](fabric/sales.pq) | Dataflow Gen2 M query |
| [`fabric/measures.dax`](fabric/measures.dax) | semantic model measures |
| [`fabric_dataflow_api.py`](fabric_dataflow_api.py) | on-demand refresh, daily schedule and polling through the Fabric API |
| [`dashboard/`](dashboard) | `template.html`, `aggregation.js`, texts in PT-BR and EN; `index.html` is generated by `build_sales_dashboard.py` |
| [`data/Dados_Vendas.xlsx`](data) | spreadsheet from the material |
| [`data/pbix_visuals.json`](data/pbix_visuals.json) | the visuals of the course .pbix, read from `Report/Layout` |
| `test_*.py`, `dashboard/i18n.test.mjs` | tests (pytest calls the Node ones) |

## How to run

From the repository root:

```
pip install -r requirements.txt
python -m pytest projects/09-dataflow-powerbi
python projects/09-dataflow-powerbi/build_sales_dashboard.py
```

The dashboard tests use Node; without it, they are skipped. To open the dashboard locally, just open `dashboard/index.html` in the browser. The API script takes the workspace id, the Dataflow id and a user token in `FABRIC_TOKEN`:

```
az account get-access-token --resource https://api.fabric.microsoft.com --query accessToken -o tsv
python fabric_dataflow_api.py <workspace_id> <dataflow_id>
```

## Limitations

- Nothing on the Fabric side was executed. The M query and the DAX measures are translations of the Python code, and there is no way to guarantee here that Power Query gives exactly the same result, for example in type conversions with the pt-BR culture.
- The gateway, the service account, the publishing and the workspace lineage are only described.
- With 100 synthetic rows, the findings about the ranking hold for this spreadsheet. The general point is the sample size: with 15 to 29 sales per category, a share 6 percentage points above the average is still within random variation.
