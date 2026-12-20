# Rabi Shield

Local-first prototype for parametric frost cover. For the hackathon requirement, we use the AWS open-source Strands Agents SDK with a local model; a live AWS deployment is optional for this path.

## What this prototype is for

Rabi Shield estimates the chance of a frost trigger from historical daily minimum temperatures, gives a transparent premium estimate, and demonstrates policy settlement against recorded or simulated weather observations.

## Data honesty

Open-Meteo historical temperatures are ERA5-family reanalysis values for a grid cell, not measurements from a station or a farmer's field. Reanalysis smooths extremes, and grass-level frost is often colder than 2 m air temperature. The trigger temperature is therefore a proxy index with basis risk. We will show this limitation in the UI and README.

## Local-first plan

1. Build and inspect the historical data and fitting pipeline.
2. Implement the stochastic model and quote calculation.
3. Add a local UI and a persistent local policy and payout ledger.
4. Add the cold-wave simulation and verify that settlement is idempotent.
5. Revisit a cloud adapter only if it is useful and explicitly configured.

The local version will not require AWS credentials, deploy cloud resources, or call Bedrock. Strands Agents will connect to a locally hosted Ollama model. Weather history retrieval will use Open-Meteo; downloaded responses should be cached locally.

## Initial demo contract

- District: Sikar, Rajasthan
- Dates: 1–20 January 2027
- Trigger: below 2 °C for 2 consecutive nights
- Sum insured: ₹5,000

These are starting demo terms from the project brief. They are not agronomic recommendations or an insurance offer.

## Development setup

Python 3.12 or newer is needed. The current dependency ranges support standard 64-bit CPython 3.14 as well as 3.12 and 3.13. Create the project `.venv` and install the dependencies listed in `requirements.txt` before running the app. Ollama is installed project-locally under `.tools/ollama`; it is intentionally not added to the system PATH. Docker, AWS CLI, and SAM CLI are unnecessary for the local Strands path.

The virtual environment isolates the project dependencies. Based on the laptop's 16 GB RAM and 6 GB NVIDIA VRAM, the selected starting model is `qwen2.5:3b-instruct` (about 1.9 GB in Ollama's library). We can move up only if tool-call quality needs it and the laptop handles the load comfortably.

## Credits and third-party software

RabiShield uses the external packages listed in `requirements.txt`, including Strands Agents, Streamlit, NumPy, SciPy, pandas, statsmodels, Requests, PyArrow, and Plotly. Their respective project and license details are available from the linked package repositories and distribution metadata.

Weather data sources: NOAA GHCN-Daily and Open-Meteo Historical Weather API.

## Fit local district parameters

Activate `.venv` in a PowerShell terminal, then run:

```powershell
.\.venv\Scripts\Activate.ps1
python scripts\fit_all.py --districts sikar
```

The first run downloads the selected district's archive response and stores it in `data/cache/`. Subsequent runs use the cached response. Add `--refresh` only when you intentionally want to update it. The fitted JSON is written to `backend/frostquant/params/`.

## Run the local app

In PowerShell from the project folder, run:

```powershell
.\run_local.ps1
```

This starts an isolated Ollama service and then opens the Streamlit app. It selects an available local port, reads models from `data/models/`, and downloads the configured Qwen model there if it is missing. The model folder is ignored by Git, and Ollama cloud features are disabled for the local demo.

For a headless local run, use `.\run_local.ps1 -Headless -Port 8501`. The optional `-EnableAgentApi` flag turns on Streamlit's local agent API for scripted UI inspection; it remains bound to `127.0.0.1`.

## Automated frost monitoring

The **Live oracle** view includes an operator dashboard, a dry-run control, recent per-policy observations, and deterministic trigger traces. A scheduled one-shot cycle can run without Streamlit:

```powershell
.\.venv\Scripts\python.exe -m backend.frostquant.monitor --dry-run
.\.venv\Scripts\python.exe -m backend.frostquant.monitor --district sikar --live
```

Dry-run is the default and records only the monitoring audit. `--live` stores weather observations and evaluation results; it does not make the data settlement-approved. The default `open-meteo-archive` adapter retrieves daily `temperature_2m_min` from Open-Meteo Archive using the configured district coordinates and local calendar dates. These are delayed historical gridded reanalysis values, not verified station observations. The adapter waits five days by default (`FQ_WEATHER_ARCHIVE_DELAY_DAYS`), rechecks the latest seven days (`FQ_WEATHER_ARCHIVE_RECHECK_DAYS`), and times out after 12 seconds (`FQ_WEATHER_TIMEOUT_SECONDS`). It omits null temperatures, rejects malformed or out-of-range values, and caches identical district/date requests during each process run.

Configure the provider with `FQ_WEATHER_PROVIDER=open-meteo-archive`. The archive host can be set with `FQ_OPEN_METEO_ARCHIVE_URL`, and a customer API key can be supplied with `FQ_OPEN_METEO_API_KEY`; keep the key in local environment configuration, not Git. Open-Meteo currently lists its Historical Weather API for the Professional plan or higher, so an account may need the customer endpoint and key. Provider adapters implement `WeatherProvider` in `backend/frostquant/weather_monitor.py`; adding an approved station feed requires an adapter that labels values `verified_observation` and preserves source, retrieval timestamp, timezone, and provenance. Automated settlement remains disabled unless `FQ_WEATHER_SETTLEMENT_SOURCES` explicitly lists that adapter's source ID. The Open-Meteo archive adapter always labels its data `historical_reanalysis`, so it cannot authorize an automatic payout even if its source ID is listed. Forecast observations can be displayed as warnings but are not inserted into the payout observation ledger.

Schedule the one-shot command with Windows Task Scheduler or cron. For example, configure a recurring daily task to run `.\.venv\Scripts\python.exe` with arguments `-m backend.frostquant.monitor --live` and the project root as its working directory. Repeated runs are safe: observation rows are upserted by policy/date/source, and the existing single-transaction policy status change and unique payout event prevent duplicate settlement. The manual observation entry and simulated cold-wave controls remain available as local demo fallbacks.

## Demo flow

1. Open **Risk & diagnostics** to show the fitted cold-tail model and its Gaussian comparison.
2. In **Quote & agent**, price the Sikar demo contract manually or ask the Strands agent for the same quote.
3. Bind the quote as a local policy, then open **Live oracle** and inject the demo cold wave to show the ₹5,000 payout, daily trigger explanation, and ledger entry.

The oracle uses simulated observations for this demonstration. It does not represent a live insurer, real policy, or real weather settlement.

## Pricing assumptions and controls

The prototype prices a binary payout with `expected loss = sum insured × trigger probability`, `loss SD = sum insured × sqrt(p × (1-p))`, `risk loading = loading rate × loss SD`, and `gross premium = (expected loss + risk loading) / (1 - expense ratio)`. The default demonstration inputs are a 15% volatility loading and 10% expense allowance. The manual form lets the presenter vary these bounded inputs and compare premiums across thresholds. Each bound policy stores its loading and expense assumptions.

These inputs are not calibrated to market expenses, portfolio capital, correlation, reinsurance, distribution costs, or claims. The displayed single-policy CVaR is a separate risk statistic; it is not an extra premium charge. Details and limitations are in [the architecture notes](docs/architecture.md).

The **Risk & diagnostics** view also includes a portfolio reserve scenario for the five demo districts. It estimates cross-district dependence from aligned historical winter OU innovations, transforms the rank correlations to a Gaussian-copula correlation matrix, and simulates aggregate binary payouts. A t-copula option with four degrees of freedom is included as a heavier-tail stress. The indicative reserve is `max(0, portfolio CVaR₉₉ − total quoted premiums)`. It reports a repeated-batch 95% Monte Carlo interval for CVaR and reserve. This interval reflects simulation noise only; it excludes quote, model, dependence-estimation, and calibration uncertainty. This remains a sensitivity exercise, not a solvency or regulatory capital measure: each district is represented by one aggregate trigger event and quote probabilities use 4,000 paths.

The diagnostics view also provides **winter-block bootstrap uncertainty** for default-contract trigger probabilities. It resamples whole November–February seasons, refits the empirical/GPD innovation tail, and reprices the January contract using common random numbers. The block interval measures tail-fit sensitivity conditional on the full-fit seasonal mean, OU persistence, and innovation-variance model; the full-fit quote's Monte Carlo standard error and band are shown separately. With the same 100 replicates and 4,000 quote paths per replicate, the current results are:

| District | Full-fit probability | Full-fit MC SE | Winter-block 95% interval |
| --- | ---: | ---: | ---: |
| Sikar | 8.54% | 0.28 pp | 7.86–9.15% |
| Churu | 16.55% | 0.35 pp | 15.87–16.97% |
| Agra | 9.57% | 0.29 pp | 8.93–10.02% |
| Bathinda | 6.11% | 0.24 pp | 5.63–6.53% |
| Hisar | 7.95% | 0.27 pp | 7.43–8.60% |

These are model-conditional sensitivity intervals, not calibrated actuarial confidence bounds; uncertainty in the seasonal mean, OU dynamics, volatility, weather source, and field-level frost is not included.

Run the local automated checks with the standard library test runner:

```powershell
python -m unittest discover -s tests -v
```

The suite covers contract boundaries, seeded Monte Carlo repeatability, pricing formulas, copula correlation validity, winter-block bootstrap output, SQLite bind-to-payout idempotence, mocked weather responses and failures, monitoring dry-run and settlement safety, duplicate cycles, and an offline Streamlit render smoke test. It does not replace calibration, deployment, or end-to-end validation against an approved settlement provider.

The agent must gather the district, dates, threshold, consecutive nights, and insured amount; the tool applies deterministic bounds and pricing. The UI shows the extracted terms and requires an explicit confirmation before binding. The oracle lists each observation, its source, missing dates, temperature comparison, and consecutive-night count. Simulated observations remain labelled as simulated.

See the [competition demo script](docs/demo_script.md) for a timed presenter flow and setup notes.

## Current status

The project virtual environment and Python dependencies are installed. Historical data and fitted parameters are cached for all five demo districts. The Ollama runtime and Qwen model are stored locally and ignored by Git. The local Strands agent has produced a quote using the Monte Carlo pricing tool. For the demo Sikar contract, a 20,000-path quote was approximately 8.8% trigger probability and ₹727 gross premium; this is a model estimate, not an agronomic recommendation or a live insurance price.

| District | φ | κ / day | ξ | Tail mass | Winter exceedances |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sikar | 0.701 | 0.355 | -0.140 | 10% | 371 |
| Churu | 0.740 | 0.302 | -0.183 | 10% | 371 |
| Agra | 0.755 | 0.282 | -0.104 | 12% | 445 |
| Bathinda | 0.751 | 0.286 | -0.095 | 10% | 371 |
| Hisar | 0.760 | 0.275 | -0.118 | 12% | 445 |

## Validation and station comparison

Run a rolling-origin backtest using the cached reanalysis series:

```powershell
python scripts\validate_backtest.py
```

The script refits each district before each winter from 2016–2025 and forecasts six consecutive 20-day contract windows per winter. It compares event probabilities with the same ERA5-family grid-cell Tmin source used for fitting, and reports Brier scores against an expanding historical-frequency baseline. Forecast, summary, and reliability CSVs are written under `data/validation/` (ignored by Git).

The current 300-window run recorded only 2 frost triggers. The nominal 95% Wilson interval for the observed rate is 0.18–2.40%; this treats windows as independent and does not account for the six overlapping seasonal windows per district-year. Results remain screening diagnostics, not evidence that rare-event probabilities are calibrated:

| District | Triggers / windows | Mean forecast | Brier skill vs past-rate baseline |
| --- | ---: | ---: | ---: |
| Sikar | 0 / 60 | 3.34% | +39.2% |
| Churu | 1 / 60 | 4.04% | +8.5% |
| Agra | 0 / 60 | 3.11% | -78.9% |
| Bathinda | 0 / 60 | 1.92% | +17.2% |
| Hisar | 1 / 60 | 1.93% | +3.5% |
| All | 2 / 300 | 2.87% | +7.4% |

Negative skill means the model scored worse than the past-rate baseline for that district. With only two events, the scores can move substantially when a few winters change. The app calls this out and avoids presenting the results as a pricing validation.

The **Risk & diagnostics** view compares each district's reanalysis grid with quality-flag-passing NOAA GHCN-Daily station observations. The local station files are ignored by Git. The current matches are:

| Grid district | NOAA station | Distance | Matched days | Cold-season bias (grid − station) | Cold-season MAE | Daily cold-label mismatch | Complete 20-day windows | Window trigger mismatch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sikar | Jaipur Sanganer | 109.7 km | 7,182 | −1.04 °C | 1.69 °C | 0.8% | 7 | 0.0% |
| Churu | Churu | 7.0 km | 3,533 | +1.97 °C | 2.46 °C | 8.6% | 17 | 17.6% |
| Agra | Gwalior | 107.7 km | 8,354 | +0.90 °C | 1.37 °C | 1.9% | 12 | 0.0% |
| Bathinda | Ganganagar | 104.2 km | 3,664 | +0.66 °C | 1.43 °C | 1.2% | 29 | 3.4% |
| Hisar | Hissar | 2.3 km | 8,193 | +1.15 °C | 1.70 °C | 2.1% | 26 | 7.7% |

Only Hisar and Churu have stations close to the district coordinate; Jaipur, Gwalior, and Ganganagar are over 100 km away. The station periods and completeness also differ. The 20-day mismatch counts are especially small and should not be read as stable local-risk estimates. Differences reflect the station/grid pair and its spatial separation, not a clean estimate of Rabi Shield model error. All five comparisons can be refreshed with:

```powershell
python scripts\fetch_ghcnd_station.py IN019131301 --out data\stations\sikar-IN019131301.csv
python scripts\fetch_ghcnd_station.py IN019100500 --out data\stations\churu-IN019100500.csv
python scripts\fetch_ghcnd_station.py IN011150300 --out data\stations\agra-IN011150300.csv
python scripts\fetch_ghcnd_station.py IN019120700 --out data\stations\bathinda-IN019120700.csv
python scripts\fetch_ghcnd_station.py IN006031000 --out data\stations\hisar-IN006031000.csv
python scripts\analyze_basis_risk.py sikar data\stations\sikar-IN019131301.csv
python scripts\analyze_basis_risk.py churu data\stations\churu-IN019100500.csv
python scripts\analyze_basis_risk.py agra data\stations\agra-IN011150300.csv
python scripts\analyze_basis_risk.py bathinda data\stations\bathinda-IN019120700.csv
python scripts\analyze_basis_risk.py hisar data\stations\hisar-IN006031000.csv
```

Exact-date matching is used; no missing station days are filled. NOAA GHCN-Daily is a quality-reviewed collection of station data with coverage varying by station; Rabi Shield filters observations with non-empty quality flags. Open-Meteo describes its historical data as gridded weather-model/reanalysis data, so the two sources are intentionally shown as distinct measurement types. All stations measure standard station air temperature, not crop-level or grass temperature.

Sources: [NOAA GHCN-Daily](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily) · [Open-Meteo historical weather documentation](https://open-meteo.com/en/docs/historical-weather-api).
