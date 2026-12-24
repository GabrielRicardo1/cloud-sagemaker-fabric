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

# id que aparece no campo ids de outro evento vivo, atualizado depois, é o mesmo tremor com outro id
donos = (s.where("status <> 'deleted'")
         .select(F.col("id").alias("dono"), F.col("updated").alias("updated_dono"),
                 F.explode(F.split(F.expr("trim(BOTH ',' FROM ids)"), ",")).alias("apelido"))
         .where("apelido <> '' AND apelido <> dono"))
apelidos = (donos.join(s, donos.apelido == s.id)
            .where(donos.updated_dono > s.updated)
            .select(s.id).distinct())

gold = (s.where("status <> 'deleted'")
        .join(apelidos, "id", "left_anti")
        .drop("ids")
        .withColumn("sig_class", F.when(F.col("sig") < 100, "Low")
                                  .when(F.col("sig") < 500, "Moderate")
                                  .otherwise("High")))

gold.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable("terremotos_gold")
