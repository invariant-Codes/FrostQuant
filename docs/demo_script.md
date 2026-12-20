# Rabi Shield competition demo script

**Target length:** 3–4 minutes  
**Demo contract:** Sikar mustard, 1–20 January 2027, Tmin below 2 °C for 2 consecutive nights, sum insured ₹5,000.

## Before the demo

1. From the project folder, start a clean local database for this run and launch Rabi Shield:

   ```powershell
   $env:FQ_DB_PATH = (Join-Path $PWD 'work\competition-demo.sqlite3')
   .\run_local.ps1
   ```

2. Confirm the app opens, the local Qwen model is present, and all five district fits are available.
3. Keep internet access only for the initial setup or any intentional Open-Meteo / NOAA refresh. The main demo can run locally from cached data and the local model.

## Talk track and clicks

### 1. Problem and approach — 20 seconds

> “A small grower may lose a crop after a short frost event, but ordinary insurance claims are slow to verify. Rabi Shield explores a parametric cover: define a temperature index and consecutive-night trigger, estimate the risk, then show exactly how the payout rule works.”

### 2. Risk diagnostics — 45 seconds

Open **Risk & diagnostics**, select **Hisar**, and point to the fitted OU / EVT diagnostics and station comparison.

> “The long history is ERA5-family gridded reanalysis. We compare it separately with quality-filtered station observations. For Hisar, the grid ran about 1.15 °C warmer during the cold season in our matched sample. Only 26 full contract windows were available, so that mismatch is an early warning, not a stable estimate.”

Optionally select **Churu** to show the nearby station comparison and the large variation across district/station pairs. Open the cold-tail fit uncertainty control to show the winter-block probability interval; explain that mean, persistence, and variance uncertainty remain outside that interval.

Click **Run validation for this district**.

> “We refit before each winter and scored later 20-day windows. Across five districts, the backtest saw only two frost triggers in 300 windows. We show the score and the evidence limit together; the model is a prototype, and the event sample is too small to claim calibrated prices.”

If time allows, scroll to **Portfolio tail risk and reserve**, keep the five default exposures, and click **Estimate portfolio reserve**.

> “This is an illustrative five-district stress scenario. The reserve is based on 99% portfolio CVaR, and the interval shows simulation noise only. It does not capture uncertainty in the model or the historical dependence estimate, so it is not a capital recommendation.”

### 3. Quote and agent — 60 seconds

Open **Quote & agent**. In the manual form, price the Sikar contract. Expand **Pricing assumptions**, explain the volatility loading and expense allowance, and click **Show ±1 °C threshold sensitivity**.

> “The model estimates the trigger probability by simulation. A transparent formula turns expected payout plus a volatility loading into a gross premium. The loading and expense allowance are demo inputs, not insurer-calibrated rates.”

Then ask the Strands assistant:

> “Quote Sikar mustard from 1 January 2027 to 20 January 2027, if daily minimum temperature is below 2 °C for 2 consecutive nights, with ₹5,000 insured.”

Review the displayed extracted terms and quote. Click **Confirm terms and bind this local policy**.

> “Strands runs the local tool flow. The deterministic pricing code calculates the probability and premium; the language model does not choose the price. We confirm the extracted terms before saving a policy.”

### 4. Oracle and ledger — 45 seconds

Open **Live oracle** and select the newly bound policy. Click **Inject demo cold wave**.

> “The oracle now shows each simulated Tmin, its source, threshold result, and consecutive-night count. The second qualifying night triggers the payout, and the ledger records one payout event. Missing dates reset the run instead of being treated as warm observations.”

### 5. Close — 15 seconds

> “Rabi Shield combines a transparent stochastic risk model, an AWS open-source agent framework, and an auditable local payout demo. The next validation milestone is denser local station and field-level temperature data so we can test the index against the temperatures crops actually experience.”

## Presenter notes

- Label simulated observations as simulated; do not present them as live weather or an actual insurance payment.
- Do not call the current premium a market price. The loading and expense inputs are placeholders, and only two held-out triggers were observed in the current reanalysis backtest.
- The station comparison covers station air temperature, not crop-canopy or grass temperature.
- If the agent needs a clarification, answer with the missing terms. If local model inference is unavailable, use the manual form; it uses the same deterministic quote service.
- Reset only the dedicated competition-demo database between rehearsals. Do not delete the normal local policy database.
