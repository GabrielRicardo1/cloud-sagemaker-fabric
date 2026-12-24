-- Consultas no SQL analytics endpoint do lakehouse lh_terremotos (T-SQL, só leitura nas tabelas).
-- As mesmas consultas, em DuckDB, rodam no notebook sobre a gold local.

-- terremotos por dia e classe de significância
SELECT CAST([time] AS date) AS dia, sig_class, COUNT(*) AS eventos
FROM dbo.terremotos_gold
WHERE event_type = 'earthquake'
GROUP BY CAST([time] AS date), sig_class
ORDER BY dia, sig_class;

-- os dez maiores
SELECT TOP 10 [time], mag, magType, depth_km, place_description, status
FROM dbo.terremotos_gold
WHERE event_type = 'earthquake'
ORDER BY mag DESC;

-- o que a API devolve e não é terremoto
SELECT event_type, COUNT(*) AS eventos
FROM dbo.terremotos_gold
GROUP BY event_type
ORDER BY eventos DESC;

-- quanto ainda é preliminar, por rede
SELECT net,
       COUNT(*) AS eventos,
       SUM(CASE WHEN status = 'automatic' THEN 1 ELSE 0 END) AS automaticos
FROM dbo.terremotos_gold
GROUP BY net
ORDER BY eventos DESC;

-- view para o relatório do Power BI: só terremotos, com a faixa de magnitude ao lado da sig_class
CREATE OR ALTER VIEW dbo.vw_terremotos_relatorio AS
SELECT id, [time], latitude, longitude, depth_km, mag, magType, sig, sig_class, status, place_description,
       CASE WHEN mag < 2.5 THEN 'menor que 2,5'
            WHEN mag < 4.5 THEN '2,5 a 4,5'
            WHEN mag < 6 THEN '4,5 a 6'
            ELSE '6 ou mais' END AS faixa_mag
FROM dbo.terremotos_gold
WHERE event_type = 'earthquake';
