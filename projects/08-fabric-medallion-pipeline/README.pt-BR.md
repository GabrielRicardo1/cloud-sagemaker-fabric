# Projeto 8: pipeline bronze, silver e gold no Microsoft Fabric

[English](README.md) · **Português**

O curso monta no Fabric um lakehouse com três notebooks em sequência sobre os terremotos da API do USGS: a bronze baixa 17 e 18 de julho de 2025 e grava um JSON, a silver achata e acrescenta numa tabela Delta, a gold classifica pela significância. Um pipeline do Data Factory roda os três com agendamento, e o resto do capítulo é SQL analytics endpoint e relatório em cima da gold.

Não tenho conta no Fabric (o trial pede conta organizacional, e a do trabalho não entra nisso), então rodei local: o lakehouse é uma pasta com `Files/` e `Tables/`, as tabelas são Delta de verdade gravadas pelo `deltalake` (delta-rs), e o endpoint SQL é o DuckDB lendo essas tabelas. Os notebooks em PySpark, o pipeline do Data Factory e as consultas em T-SQL estão em [`fabric/`](fabric), **escritos e não executados**.

O que eu quis saber é se o pipeline continua certo depois de agendado, que é o ponto da aula de Data Factory. Para não depender de simulação, o [`record_runs.py`](record_runs.py) consultou a API de verdade a cada 15 minutos por duas horas, em 23/12/2026, e o notebook passa essas respostas pelos dois pipelines.

![Janela de 24 h a cada 15 minutos](figures/scheduling.png)

- **Agendado como está, o pipeline do curso repete tudo.** A silver grava com `mode('append')` e as datas estão no código, então cada execução acrescenta os mesmos eventos. Em 7 execuções diárias, a gold fica com 13.426 linhas para 1.918 terremotos. Trocando as datas por "últimas 24 horas" e rodando a cada 15 minutos, foram 2.300 linhas para 265 eventos em duas horas.
- **Uma falha da API não para o pipeline.** O notebook bronze imprime o código de erro e termina normalmente; o Data Factory marca sucesso, e a silver acrescenta de novo o arquivo da execução anterior.
- **O mesmo tremor com dois ids.** Durante a gravação, um M4,5 ao sul de Adak (Alasca) entrou como `aka2026zjdtlb` e, menos de uma hora depois, o USGS juntou essa origem com a do centro nacional: o evento virou `us7000u86p` (M4,3) e o id antigo parou de vir, nem como apagado. A gold do curso ficou com os dois.
- **Os eventos mudam por semanas.** Dos 2.513 eventos da primeira semana de novembro, 87% ainda receberam alguma atualização depois da primeira hora e 27% depois de 30 dias; 600 deles, quase todos do Alasca, tiveram a última atualização exatamente 31 dias depois do tremor. Das 870 atualizações de um dia, 245 eram de eventos com mais de 30 dias, que a janela padrão da API nem devolve.
- **Da janela do curso, 140 eventos foram apagados depois.** E com `includedeleted` vêm ainda 7 registros sem hora, sem status e em (0, 0): ids que perderam a origem numa dessas fusões. Sem tratamento, seriam tremores no Golfo da Guiné.
- **A coluna `elevation` é profundidade.** A terceira coordenada do GeoJSON do USGS é a profundidade em km, positiva para baixo. E o `type` fica de fora da silver: em novembro, 324 dos 10.760 eventos vivos não eram terremotos (pedreiras, explosões, tremores de gelo, um deslizamento).
- **A `sig_class` é uma faixa de magnitude.** O notebook explica a significância por magnitude, profundidade, população e danos, mas em 98,5% dos eventos de novembro ela é só `100·mag²/6,5`. Low vai até magnitude 2,55 e High começa em 5,7; só os 160 eventos com relatos de quem sentiu ou alerta do PAGER saem da curva.

![Revisões depois do tremor](figures/revisions.png)

## O que mudou em relação ao material

```mermaid
flowchart LR
    api[API do USGS<br>updatedafter = marca - 1 h<br>includedeleted] --> b[bronze<br>um arquivo por execução]
    b --> s[(silver<br>MERGE pelo id,<br>só se updated for maior)]
    s --> g[(gold<br>sem apagados e sem<br>ids fundidos)]
    g --> sql[SQL endpoint<br>DuckDB local]
    s -. marca d'água: max updated .-> api
```

- A bronze pede `updatedafter` (tudo que mudou desde a última carga, de qualquer data) em vez de uma janela de datas, com `starttime=1900-01-01` e `includedeleted=true`, e grava cada resposta num arquivo novo em `Files/bronze/terremotos/dia=.../`. Se a API não responde 200, levanta exceção. Janela acima do limite de 20 mil eventos é dividida ao meio.
- A silver faz MERGE pelo id e só troca a linha se a versão que chegou é mais recente. Rodar duas vezes não muda nada.
- A gold é recalculada inteira da silver, sem os apagados e sem ids que aparecem no campo `ids` de um evento vivo atualizado depois.
- Colunas: `depth_km` no lugar de `elevation`, e `event_type`, `status`, `net` e `ids` a mais.
- O pipeline tem `concurrency: 1` e `retry` na bronze, e a silver recebe o caminho do arquivo que a bronze gravou (`@activity('bronze').output.result.exitValue`).

Na gravação, a gold da minha versão bateu com a consulta de conferência: os mesmos 265 eventos, nenhuma linha repetida, nenhuma versão velha, e nenhuma das 424 versões atualizadas no período ficou de fora dos pedidos incrementais.

## Arquivos

| arquivo | conteúdo |
|---|---|
| [medallion-pipeline.ipynb](medallion-pipeline.ipynb) | o projeto: dados da janela do curso, sig x magnitude, curso agendado, falha da API, revisões, as duas horas gravadas, histórico Delta e as consultas do endpoint |
| [medallion.py](medallion.py) | os dois pipelines locais: `run_course` (o que os notebooks do curso fazem) e `run` (incremental com MERGE) |
| [record_runs.py](record_runs.py) | consulta a API em rodadas, como um agendamento, e grava as respostas |
| [test_medallion.py](test_medallion.py) | API falsa com os mesmos parâmetros do USGS: repetição e falha no curso, idempotência, revisão, versão velha que chega depois, apagado, evento antigo revisado, id fundido, divisão acima do limite, histórico Delta, pipeline do Fabric e o achatamento em Spark igual ao do pandas |
| [fabric/](fabric) | `01_bronze.py`, `02_silver.py` e `03_gold.py` no formato de notebook do Fabric, `pipeline.json` do Data Factory e `endpoint_queries.sql` em T-SQL. Não executados |
| `data/` | a janela do curso e novembro de 2026 baixados em 23/12/2026, as atualizações de um dia e as nove rodadas gravadas, em JSON compactado |

## Como rodar

```
pip install -r requirements.txt
python -m pytest projects/08-fabric-medallion-pipeline
jupyter lab projects/08-fabric-medallion-pipeline/medallion-pipeline.ipynb
```

O notebook não usa rede; lê só o que está em `data/`. Para gravar outras rodadas: `python record_runs.py data/recording --runs 9 --interval 900`. O teste que compara o Spark com o pandas só roda com `pyspark` instalado (fica de fora do CI).

## Limites

- Nada rodou no Fabric. O comportamento do lakehouse, do pipeline e do agendamento vem dos notebooks do curso e da documentação; o que eu executei foi a mesma lógica em pandas e delta-rs, e o achatamento em Spark local.
- A versão que o curso baixou em julho de 2025 não existe mais na API. O que mostro da janela do curso é como ela está hoje.
- Duas horas de gravação mostram repetição, fusão de ids e revisões dentro do dia, mas nenhum evento apagado nem atraso de indexação. A margem de uma hora na marca d'água é uma precaução, não algo que eu tenha visto acontecer.
- Não fiz o orçamento da capacidade do Fabric: a API de preços do Azure não respondeu da minha rede, e não quis pôr número sem fonte.
- O relatório do Power BI não está aqui. As consultas que o alimentariam estão em `endpoint_queries.sql` e rodam no notebook pelo DuckDB.
