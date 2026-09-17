# Weather panel (external data)

Daily weather and 2015–2024 climate normals for the 47 districts in the
competition data. `src/weather.py` downloaded these files, and the model reads
them through `weather.load()`. They are byte-identical to the Kaggle Dataset
(`gdz-weather-panel`) attached to the scoring notebook.

| file | rows | contents |
|---|---|---|
| `weather_daily.parquet` | 29,986 | district × day, 2024-11-01 → 2026-07-31: temperature, apparent temperature, humidity, precipitation, radiation, wind, daylight |
| `weather_agri.parquet` | 29,986 | district × day, same range: FAO-56 reference evapotranspiration (ET0), root-zone soil moisture (0–100 cm), vapour pressure deficit, sunshine |
| `weather_clim.parquet` | 17,155 | district × day-of-year normals (2015–2024) for mean and max temperature |
| `weather_agri_clim.parquet` | 17,155 | district × day-of-year normals (2015–2024) for ET0, precipitation and soil moisture, plus each district's 90th-percentile soil moisture (`w_sm_ref`) |

## Source and licence

Weather data by **[Open-Meteo](https://open-meteo.com/)** (Historical Weather
API), licensed under
**[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)**. The underlying
data is the **ERA5 / ERA5-Land reanalysis** from the **Copernicus Climate
Change Service (C3S) at ECMWF**.

Changes made: variables are renamed to `w_*` columns. The two normals files
are not downloaded as-is: they are computed from the 2015–2024 daily archive as
day-of-year means smoothed over a centred 15-day window
(`weather.build_climatology`, `weather.build_agri_climatology`).

This licence covers these four files only. The code in this repository is
MIT-licensed (see `LICENSE`).

## Rebuilding

```bash
.venv/bin/python src/weather.py --force   # ~7 min; writes data/interim/, not here
```

`weather.load()` looks in `data/interim/` first, then here, then under
`/kaggle/input`. A rebuild therefore takes precedence without touching these
files. Open-Meteo's free tier limits requests by weight, so the download is
slow on purpose and resumable (`docs/EXTERNAL-DATA.md` §4).
