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

# # Gold
#
# Recalculada inteira a partir da silver a cada execução (poucas dezenas de milhares de linhas por mês).
# Saem os eventos apagados pelo USGS e os ids que viraram apelido de outro evento; entra a `sig_class` do curso.

# CELL ********************

from pyspark.sql import functions as F

s = spark.read.table("terremotos_silver")

# an id listed in the ids field of another live event, updated later, is the same quake under another id
owners = (s.where("status <> 'deleted'")
         .select(F.col("id").alias("owner"), F.col("updated").alias("owner_updated"),
                 F.explode(F.split(F.expr("trim(BOTH ',' FROM ids)"), ",")).alias("alias"))
         .where("alias <> '' AND alias <> owner"))
aliases = (owners.join(s, owners.alias == s.id)
            .where(owners.owner_updated > s.updated)
            .select(s.id).distinct())

gold = (s.where("status <> 'deleted'")
        .join(aliases, "id", "left_anti")
        .drop("ids")
        .withColumn("sig_class", F.when(F.col("sig") < 100, "Low")
                                  .when(F.col("sig") < 500, "Moderate")
                                  .otherwise("High")))

gold.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable("terremotos_gold")
