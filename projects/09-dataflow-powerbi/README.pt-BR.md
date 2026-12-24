# Projeto 9: Dataflow Gen2 no Microsoft Fabric e painel do Power BI

[English](README.md) · **Português**

No curso, uma planilha de vendas em Excel entra num Dataflow Gen2 do Fabric pelo gateway de dados local, é tratada no Power Query e vira a tabela que o Power BI Desktop consome. O relatório é publicado no serviço, com refresh agendado e a linhagem visível no workspace.

Não tenho tenant do Fabric (e o da empresa está fora de cogitação), então o projeto ficou assim:

- a consulta do Dataflow está escrita em M em [`fabric/sales.pq`](fabric/sales.pq), e as medidas do modelo, em DAX, em [`fabric/measures.dax`](fabric/measures.dax). As duas são a tradução do que roda aqui e nunca foram executadas no serviço;
- a mesma transformação, passo a passo, roda em pandas em [`sales_flow.py`](sales_flow.py), com testes;
- o refresh sob demanda e o agendamento pela API REST do Fabric estão em [`fabric_dataflow_api.py`](fabric_dataflow_api.py), testados contra um servidor falso;
- o relatório virou um **[painel](https://gabrielricardo1.github.io/cloud-sagemaker-fabric/projects/09-dataflow-powerbi/dashboard/)** em HTML, com segmentação por região e filtro cruzado como no Power BI. As contas da página estão em JavaScript e um teste confere que elas dão o mesmo resultado que o Python.

Os dados são sintéticos: 100 vendas inventadas que vêm com o material do curso.

![Painel com a região Nordeste e a Loja A selecionadas](figures/dashboard.png)

O que saiu:

- A planilha é sorteio puro. O preço por unidade (valor dividido por quantidade) segue uma uniforme entre R$ 10 e R$ 1.000 (teste KS, p = 0,96), sem relação com o produto: a mesma calça sai de R$ 21,56 a R$ 994,11 a unidade, um tablet de R$ 16,87 a R$ 802,55. A quantidade é uniforme de 1 a 20, e loja e região são independentes (qui-quadrado, p = 0,68): toda loja vende nas cinco regiões.
- O ranking do painel não diz nada. Roupas leva 26,5% do valor vendido, mas, em planilhas geradas do mesmo jeito com as cinco categorias com a mesma chance, a líder fica com uma fatia desse tamanho ou maior em 51% das vezes. Reamostrando as 100 linhas, Roupas fica em primeiro em 59% das reamostras. Entre as lojas, a A fatura 2,2 vezes a B, e o sorteio produz essa distância em 33% das planilhas.
- A dispersão "Quantidade x Valor Total" do relatório do curso mostra um ponto só. Ela recebe as duas somas sem campo de detalhe, então desenha o total da seleção, que muda de lugar quando se troca a região. Com a venda como detalhe aparecem as 100 linhas e, com elas, as duas retas do preço sorteado.
- O .pbix do material não traz dados: é uma conexão ao modelo publicado no serviço. Todos os visuais usam soma implícita (`Sum(Dados.Quantidade)`), nenhum usa medida. Aqui cada número virou uma medida DAX com nome.

![Preço por unidade de cada venda, por produto](figures/price-by-product.png)

![Fatia de cada categoria e loja contra a faixa do sorteio](figures/shares-vs-random.png)

## Do Excel ao relatório

```mermaid
flowchart LR
    XL[Dados_Vendas.xlsx<br>pasta local] --> GW[Gateway de<br>dados local]
    GW --> DF[Dataflow Gen2<br>consulta M]
    DF --> ST[(Lakehouse de<br>staging do Dataflow)]
    ST --> SM[Modelo semântico<br>medidas DAX]
    SM --> RP[Relatório<br>Power BI]
    AG[Agenda de refresh<br>conta de serviço] -.-> DF
```

| etapa | no curso | aqui |
|---|---|---|
| origem | planilha numa pasta da máquina do gateway | `data/Dados_Vendas.xlsx`, conferida por SHA-256 no teste |
| transformação | Power Query no Dataflow Gen2 | `fabric/sales.pq` (escrita) e `sales_flow.transform` (executada) |
| tabela | staging do Dataflow, lida pelo conector de Dataflows do Power BI | DataFrame do pandas |
| modelo | soma implícita nos visuais | `fabric/measures.dax` e `sales_flow.measures` / `group_by` |
| relatório | .pbix publicado no workspace | `dashboard/index.html`, no GitHub Pages |
| refresh | agenda no serviço, credencial da conta de serviço no gateway | `fabric_dataflow_api.py` (escrito, não executado) |

A consulta M e o Python seguem a mesma ordem: promover o cabeçalho, aparar os textos, converter os números, tirar o que não converte, exigir quantidade inteira e positiva e valor positivo e calcular o preço por unidade com 4 casas, que é o que o tipo Moeda do Power Query guarda. A planilha do curso passa inteira; o notebook mostra as regras numa cópia com defeitos (texto na quantidade, quantidade 2,5, loja vazia) e o motivo de cada linha descartada.

## Refresh, gateway e conta de serviço

O que a documentação do Fabric dizia em dezembro de 2026, e que ficou no código ou nas validações:

- O refresh sob demanda é um `POST .../dataflows/{id}/jobs/execute/instances`, que devolve 202 com a URL da execução no cabeçalho `Location`; o agendamento é um `POST .../jobs/execute/schedules` com uma configuração `Daily`, `Weekly`, `Monthly` ou `Cron`. As duas APIs estão em preview.
- O refresh agendado do Dataflow Gen2 vai até 48 vezes por dia, e `daily_schedule_body` recusa mais horários que isso. Há também um teto de 300 refreshes em 24 horas, contando os sob demanda.
- A agenda é pausada sozinha quando tudo falha por 72 horas (com pelo menos 6 tentativas). Por isso vale a conta de serviço do curso: se a senha de um usuário comum expira, o refresh para em três dias.
- Se uma consulta do Dataflow passa pelo gateway, todas passam.
- A documentação se contradiz sobre service principal. A página das duas APIs acima diz que ele não é aceito, enquanto a página de refresh diz que Dataflows Gen2 com CI/CD aceitam refresh disparado por service principal, desde que o gateway seja da versão 3000.334 ou posterior. Fiquei com a conta de usuário, que é o que o curso faz.
- Desde abril de 2026 não dá mais para criar Dataflow Gen2 sem integração com CI/CD e Git. A migração de Gen1 para Gen2 que o curso indica na bibliografia cai direto nesse tipo.

## O que mudou em relação ao material

- Medidas DAX explícitas (quantidade, valor, vendas, preço médio por unidade, valor médio por venda, % do valor com `ALLSELECTED` e ranking com `RANKX`) no lugar das somas implícitas.
- Validação na consulta, com motivo para cada linha descartada, em vez de só trocar os tipos.
- Dispersão por venda em vez da soma contra soma, e barras por loja em vez do mapa de árvore, que é difícil de comparar. O painel alterna entre valor e unidades; o relatório do curso só mostra unidades nos gráficos.
- O painel avisa que o dado é sintético, e o notebook mede quanto do ranking é sorteio.

## Arquivos

| arquivo | o que é |
|---|---|
| [`dataflow-powerbi.ipynb`](dataflow-powerbi.ipynb) | notebook com a consulta, os testes de geração, a simulação do ranking e as figuras |
| [`sales_flow.py`](sales_flow.py) | a consulta do Dataflow e as medidas em pandas |
| [`sales_analysis.py`](sales_analysis.py) | testes de geração, simulação de planilhas sorteadas e reamostragem |
| [`fabric/sales.pq`](fabric/sales.pq) | consulta M do Dataflow Gen2 |
| [`fabric/measures.dax`](fabric/measures.dax) | medidas do modelo semântico |
| [`fabric_dataflow_api.py`](fabric_dataflow_api.py) | refresh sob demanda, agenda diária e acompanhamento pela API do Fabric |
| [`dashboard/`](dashboard) | `template.html`, `aggregation.js`, textos em PT-BR e EN; `index.html` é gerado por `build_sales_dashboard.py` |
| [`data/Dados_Vendas.xlsx`](data) | planilha do material |
| [`data/pbix_visuals.json`](data/pbix_visuals.json) | os visuais do .pbix do curso, lidos do `Report/Layout` |
| `test_*.py`, `dashboard/i18n.test.mjs` | testes (o pytest chama os do Node) |

## Como rodar

Da raiz do repositório:

```
pip install -r requirements.txt
python -m pytest projects/09-dataflow-powerbi
python projects/09-dataflow-powerbi/build_sales_dashboard.py
```

Os testes do painel usam o Node; sem ele, são pulados. Para abrir o painel localmente basta o `dashboard/index.html` no navegador. O script da API pede o id do workspace, o do Dataflow e um token de usuário em `FABRIC_TOKEN`:

```
az account get-access-token --resource https://api.fabric.microsoft.com --query accessToken -o tsv
python fabric_dataflow_api.py <workspace_id> <dataflow_id>
```

## Limites

- Nada do lado do Fabric foi executado. A consulta M e as medidas DAX são a tradução do Python, e não há como garantir aqui que o Power Query dê exatamente o mesmo resultado, por exemplo nas conversões de tipo com cultura pt-BR.
- O gateway, a conta de serviço, a publicação e a linhagem do workspace ficaram só descritos.
- Com 100 linhas sintéticas, os achados sobre o ranking valem para esta planilha. O ponto geral é o tamanho da amostra: com 15 a 29 vendas por categoria, uma fatia 6 pontos percentuais acima da média ainda está dentro do sorteio.
