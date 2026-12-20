# Rabi Shield local architecture

## Runtime and data flow

```mermaid
flowchart LR
    subgraph DataPreparation[Historical data and fitting]
        OM[Open-Meteo Archive\nERA5-family daily Tmin] --> Cache[(Local JSON cache)]
        Cache --> Fit[Seasonal OU + EVT fitter]
        Fit --> Params[(District parameter files)]
    end

    subgraph App[Local Streamlit app]
        Farmer[User / demo operator] --> UI[Streamlit UI]
        UI --> Manual[Manual contract form]
        UI --> Agent[Strands Agents SDK]
        Agent --> Ollama[Local Ollama + Qwen 2.5 3B]
        Agent --> Tool[Deterministic quote tool]
        Manual --> Quote[Quote service]
        Tool --> Quote
        Params --> Quote
        Quote --> Model[Monte Carlo trigger model]
        Model --> Pricing[Expected loss + risk loading + expenses]
        Pricing --> Review[Displayed quote and extracted terms]
        Review -->|Explicit user confirmation| Policy[(Local SQLite policy store)]
        Policy --> Oracle[Local trigger oracle]
        Oracle --> Ledger[(Observation and payout ledger)]
        ManualObs[Recorded manual observations] --> Oracle
        Sim[Clearly labelled cold-wave simulation] --> Oracle
    end

    subgraph Validation[Offline diagnostics]
        NOAA[NOAA GHCN-Daily station Tmin] --> Basis[Grid-to-station basis comparison]
        Cache --> Basis
        Cache --> Backtest[Walk-forward reanalysis backtest]
        Params --> Backtest
    end
```

## Boundaries

- **The model does not set a price.** Strands extracts contract terms and calls a local deterministic quote tool. Rabi Shield validates the values, runs the Monte Carlo model, and applies the documented premium formula.
- **The user confirms agent terms before binding.** A quote is only a proposal until the user reviews the district, dates, trigger, and insured amount and selects the confirmation action.
- **The oracle uses recorded values.** Missing days do not count as warm readings and reset a consecutive-night run. Simulated readings are marked in the ledger and the demo simulator overrides another source on the same date.
- **Training and observation sources stay distinct.** Open-Meteo gridded reanalysis is used to fit and backtest the proxy model. NOAA GHCN-Daily station data are used only for a separate basis comparison; they are not silently merged into the fit.
- **The demo is local-first.** Streamlit, Strands, Ollama, model files, parameters, and SQLite run on the laptop. The project does not need AWS credentials or provision cloud resources. Strands Agents is the AWS open-source component.

## Premium calculation

For a binary payout with probability `p` and sum insured `S`:

```text
expected loss      = S × p
loss standard dev. = S × sqrt(p × (1 - p))
risk loading       = alpha × loss standard deviation
gross premium      = (expected loss + risk loading) / (1 - expense ratio)
```

The demo defaults are `alpha = 15%` and `expense ratio = 10%`. The UI exposes bounded sensitivity controls, and each policy stores the selected rates. These defaults are placeholders; they are not calibrated to an insurer's expenses, capital, reinsurance, portfolio correlation, distribution costs, or observed claims. Single-policy 99% CVaR is displayed as a tail statistic and is not added again to the premium.

## Portfolio tail risk and reserve

The Risk & diagnostics view builds a five-district scenario using the same 1–20 January 2027 demo window and each district's default threshold and streak. For dependence, the app aligns cached daily histories, computes seasonal OU innovations using each district's fitted parameters, standardizes them, filters to November–February, estimates Spearman correlations, converts them to Gaussian-copula latent correlations, and projects the result to a positive-semidefinite correlation matrix. It then simulates each district's trigger as one binary aggregate exposure. The optional four-degree-of-freedom t-copula is a stress scenario for stronger joint tail dependence.

The displayed indicative reserve is `max(0, CVaR₉₉(aggregate payouts) − aggregate quoted premiums)`. The default scenario uses one policy per district and ₹5,000 insured per policy; these can be changed in the view. Quotes use 4,000 paths per district and portfolio losses use eight independent simulation batches at the selected path count per batch. The UI reports a 95% repeated-batch Monte Carlo interval for CVaR and reserve. That interval measures simulation noise only; it does not account for uncertainty in the quote probabilities, fitted models, historical correlation, or future weather. This does not model dependence among policies within a district, policy-level contract differences, reinsurance, capital costs, or basis risk. The correlation is estimated from reanalysis, not field observations, and the probabilities are weakly validated because the historical backtest contains very few frost events. Treat the result only as an illustrative sensitivity analysis, not pricing advice, a solvency measure, or a regulatory reserve.

The quote probability uncertainty control resamples complete November–February residual seasons, refits the empirical/GPD innovation tail, and reprices a fixed January contract. It conditions on the full-fit seasonal mean, OU persistence, and innovation-variance model. Common random numbers reduce quote simulation noise between bootstrap replicates; the full-fit Monte Carlo standard error is shown separately. The dependence table uses the same whole-season block resampling to report pairwise 95% intervals for latent Gaussian correlations. These are displayed as diagnostics and are not propagated into the current portfolio reserve interval. Both methods are limited by about 32 winter seasons and reanalysis-derived inputs; they do not establish field-level calibration.

The station diagnostics now load one NOAA GHCN-Daily station for each demo district. Station proximity ranges from about 2 km (Hisar) and 7 km (Churu) to more than 100 km (Sikar, Agra, Bathinda). Coverage and matched windows vary, so comparisons for remote stations are spatial context rather than collocated validation.

## Automated checks

Run `python -m unittest discover -s tests -v` from the project root. The suite checks trigger boundaries, reproducibility, pricing calculations, copula matrix repair, synthetic winter-block bootstrap output, SQLite binding/settlement behavior, and an offline Streamlit render smoke test. It is a compact local suite, not a substitute for live-service integration, deployment, or rare-event calibration testing.

## Current limits

- Backtesting has very few realized frost triggers, so probability calibration and premium adequacy remain unproven.
- Grid-to-station comparison currently has one close station example and sparse complete contract windows. Standard station air Tmin is still not grass or crop-canopy temperature.
- The oracle accepts manually recorded observations or clearly labelled simulated observations. It is not a live insurer or automatic weather settlement service.
