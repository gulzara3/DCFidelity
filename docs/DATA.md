# Data sources

The repository does not redistribute raw data. The notebook downloads every dataset itself and records
its source, licence and SHA-256 hash in `summary.json` and in the evidence graph. If you prefer to
download by hand, place the files in `<output folder>/raw/` and the notebook will use them.

| Dataset | Used for | Provider and access | Licence | Citation |
|---|---|---|---|---|
| Frontier facility energy data, 2023 | The real facility: compute, accessory and total power, waste heat | ORNL, via Figshare article 24391240 ([doi:10.6084/m9.figshare.24391240](https://doi.org/10.6084/m9.figshare.24391240)), downloaded through the Figshare API | CC BY 4.0 | Sun et al. (2024), *Scientific Data* 11, 1077, [doi:10.1038/s41597-024-03913-w](https://doi.org/10.1038/s41597-024-03913-w) |
| Historical weather (temperature, humidity), 2023 | Cooling and water models of the simulated facilities; weather context for Frontier | [Open-Meteo historical weather API](https://open-meteo.com/en/docs/historical-weather-api) (ERA5-based) | CC BY 4.0 | Zippenfenig (2023), [doi:10.5281/zenodo.7970649](https://doi.org/10.5281/zenodo.7970649); Hersbach et al. (2020), [doi:10.1002/qj.3803](https://doi.org/10.1002/qj.3803) |
| Hourly public net electricity generation by source, 2023 | Hourly grid carbon intensity for DE, ES, FR, IT and SE | [Energy-Charts API](https://api.energy-charts.info), Fraunhofer ISE | CC BY 4.0 | Fraunhofer ISE, Energy-Charts |
| Life-cycle emission factors by technology | Converting the generation mix into g CO2-eq/kWh (Table S4) | IPCC AR5 WGIII Annex III, built into the notebook | n/a | Schlömer et al. (2014) |

The data licences were checked at download time and are recorded by the notebook. Check the providers'
current terms before you reuse the raw data.

## Facilities

| Facility | Type | Location (weather) | Grid zone for CUE | Notes |
|---|---|---|---|---|
| Frontier | real | Oak Ridge, TN, USA | DE (common EU reference) | Warm-water liquid cooling, true PUE 1.052 (class A) |
| SIM-EVAP-FRA | simulated | Frankfurt | DE | Air-cooled with chilled water and evaporative towers |
| SIM-HYB-MAD | simulated | Madrid | ES | Hybrid adiabatic |
| SIM-LIQ-STO | simulated | Stockholm | SE | Liquid cooling with dry coolers |
| SIM-ECON-MIL | simulated | Milan | IT | Air-side economiser |
| SIM-HYB-PAR | simulated | Paris | FR | Hybrid adiabatic, true WUE 0.410 L/kWh, 2.5% above a class limit |

Frontier is scored under the German 2023 hourly grid so that all six facilities share an EU reference for
CUE. The simulated facilities keep their full truth (energy, heat, water) for scoring every estimator.

## NLR (formerly NREL) ESIF data

The ESIF data centre dataset ([doi:10.7799/3015212](https://doi.org/10.7799/3015212)) was planned as a second
real facility. Its data catalogue was offline during the study, so ESIF was excluded rather than replaced
with stand-in data (`ESIF_MODE = "exclude"`). If the catalogue is available again, set `ESIF_MODE = "auto"`
to include it. This changes the facility set, so results will no longer match the paper.

## Raw data integrity

The SHA-256 hash of the Frontier file used in the paper is
`56a48dd66382896890dfc2e4940ec90f894bb85795ee8e85ea2708dda05796bf`. CQ1
(`queries/cq1_raw_data_behind_pue.rq`) returns it from the evidence graph. Compare it with your download to
confirm that you are using the same file.
