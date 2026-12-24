# Fabric notebook source

# METADATA ********************

# META {
# META   "kernel_info": {
# META     "name": "synapse_pyspark"
# META   },
# META   "dependencies": {
# META     "lakehouse": {
# META       "default_lakehouse_name": "lh_terremotos"
# META     }
# META   }
# META }

# MARKDOWN ********************

# # Silver
#
# Lê o arquivo que a bronze gravou nesta execução e faz MERGE na `terremotos_silver` pelo id:
# evento novo entra, evento conhecido só é trocado se a versão que chegou foi atualizada depois.
# Rodar duas vezes com o mesmo arquivo não muda nada.

# PARAMETERS CELL ********************

arquivo_bronze = ""   # @activity('bronze').output.result.exitValue

# CELL ********************

from pyspark.sql import functions as F


def achatar_spark(bruto):
    """Mesmas colunas da função achatar do medalhao.py. coordinates[2] é profundidade em km."""
    f = bruto.select(F.explode("features").alias("f")).select("f.*")
    return (f.where(F.col("id") != "")
            .select(
                "id",
                F.col("geometry.coordinates")[0].cast("double").alias("longitude"),
                F.col("geometry.coordinates")[1].cast("double").alias("latitude"),
                F.col("geometry.coordinates")[2].cast("double").alias("depth_km"),
                F.col("properties.title").alias("title"),
                F.col("properties.place").alias("place_description"),
                F.col("properties.sig").cast("long").alias("sig"),
                F.col("properties.mag").cast("double").alias("mag"),
                F.col("properties.magType").alias("magType"),
                F.col("properties.type").alias("event_type"),
                # id que perdeu a origem numa fusão de redes vem sem hora e sem status
                F.when(F.col("properties.time").isNull(), F.lit("deleted"))
                 .otherwise(F.col("properties.status")).alias("status"),
                F.col("properties.net").alias("net"),
                F.col("properties.ids").alias("ids"),
                F.timestamp_millis(F.col("properties.time")).alias("time"),
                F.timestamp_millis(F.col("properties.updated")).alias("updated"),
            ))

# CELL ********************

from delta.tables import DeltaTable
from pyspark.sql import Window

novos = achatar_spark(spark.read.option("multiline", "true").json(arquivo_bronze))
# uma versão por id, a mais recente; o MERGE falha se duas linhas da fonte casam com a mesma do alvo
ultima = Window.partitionBy("id").orderBy(F.col("updated").desc())
novos = novos.withColumn("n", F.row_number().over(ultima)).where("n = 1").drop("n")

if not spark.catalog.tableExists("terremotos_silver"):
    novos.write.format("delta").saveAsTable("terremotos_silver")
else:
    (DeltaTable.forName(spark, "terremotos_silver").alias("t")
     .merge(novos.alias("s"), "t.id = s.id")
     .whenMatchedUpdateAll(condition="s.updated > t.updated")
     .whenNotMatchedInsertAll()
     .execute())

# CELL ********************

display(spark.sql("DESCRIBE HISTORY terremotos_silver").select("version", "timestamp", "operation", "operationMetrics").limit(5))
