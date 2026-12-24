-- Queries on the SQL analytics endpoint of the lh_terremotos lakehouse (T-SQL, read-only on the tables).
-- The same queries, in DuckDB, run in the notebook on the local gold.
-- Table, view and column names are the ones deployed in the lakehouse and shown in the notebook outputs.

-- earthquakes per day and significance class
SELECT CAST([time] AS date) AS dia, sig_class, COUNT(*) AS eventos
FROM dbo.terremotos_gold
WHERE event_type = 'earthquake'
GROUP BY CAST([time] AS date), sig_class
ORDER BY dia, sig_class;

-- the ten largest
SELECT TOP 10 [time], mag, magType, depth_km, place_description, status
FROM dbo.terremotos_gold
WHERE event_type = 'earthquake'
ORDER BY mag DESC;

-- what the API returns that is not an earthquake
SELECT event_type, COUNT(*) AS eventos
FROM dbo.terremotos_gold
GROUP BY event_type
ORDER BY eventos DESC;

-- how much is still preliminary, by network
SELECT net,
       COUNT(*) AS eventos,
       SUM(CASE WHEN status = 'automatic' THEN 1 ELSE 0 END) AS automaticos
FROM dbo.terremotos_gold
GROUP BY net
ORDER BY eventos DESC;

-- view for the Power BI report: earthquakes only, with the magnitude band next to sig_class
CREATE OR ALTER VIEW dbo.vw_terremotos_relatorio AS
SELECT id, [time], latitude, longitude, depth_km, mag, magType, sig, sig_class, status, place_description,
       CASE WHEN mag < 2.5 THEN 'menor que 2,5'
            WHEN mag < 4.5 THEN '2,5 a 4,5'
            WHEN mag < 6 THEN '4,5 a 6'
            ELSE '6 ou mais' END AS faixa_mag
FROM dbo.terremotos_gold
WHERE event_type = 'earthquake';
