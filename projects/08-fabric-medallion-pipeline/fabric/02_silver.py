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


def flatten_spark(raw):
    """Same columns as the flatten function in medallion.py. coordinates[2] is depth in km."""
    f = raw.select(F.explode("features").alias("f")).select("f.*")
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
                # an id that lost its origin in a network merge comes with no time and no status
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

new_rows = flatten_spark(spark.read.option("multiline", "true").json(arquivo_bronze))
# one version per id, the latest; the MERGE fails if two source rows match the same target row
latest = Window.partitionBy("id").orderBy(F.col("updated").desc())
new_rows = new_rows.withColumn("n", F.row_number().over(latest)).where("n = 1").drop("n")

if not spark.catalog.tableExists("terremotos_silver"):
    new_rows.write.format("delta").saveAsTable("terremotos_silver")
else:
    (DeltaTable.forName(spark, "terremotos_silver").alias("t")
     .merge(new_rows.alias("s"), "t.id = s.id")
     .whenMatchedUpdateAll(condition="s.updated > t.updated")
     .whenNotMatchedInsertAll()
     .execute())

# CELL ********************

display(spark.sql("DESCRIBE HISTORY terremotos_silver").select("version", "timestamp", "operation", "operationMetrics").limit(5))
