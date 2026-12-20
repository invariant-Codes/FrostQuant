"""Three-view local Rabi Shield demo."""

from __future__ import annotations

from datetime import date, datetime, timedelta
import json
import hashlib
import importlib
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from frostquant.contracts import price, price_gaussian, window  # noqa: E402
from frostquant.districts import DISTRICTS, get_district  # noqa: E402
from frostquant.model import Params  # noqa: E402
from frostquant.quotes import PARAM_DIR, quote_contract, threshold_sensitivity  # noqa: E402
from frostquant import risk, store  # noqa: E402
from frostquant.monitor import run_monitoring_cycle  # noqa: E402
from fitting.data import history as load_history  # noqa: E402
from fitting.validation import compare_station_basis_risk, score_forecasts, walk_forward_backtest  # noqa: E402
from fitting.uncertainty import bootstrap_quote_probability  # noqa: E402


# Streamlit may rerun this file without restarting the process. Refresh an older
# cached store module once so newly added monitoring helpers are available.
if not all(hasattr(store, name) for name in (
    "latest_monitoring_run", "latest_successful_monitoring_run",
    "recent_monitoring_results", "start_monitoring_run",
)):
    importlib.reload(store)


st.set_page_config(page_title="Rabi Shield", page_icon="❄️", layout="wide")
st.title("❄️ Rabi Shield")
st.caption("Local frost-cover pricing prototype")
st.info(
    "Data honesty: historical Open-Meteo values are ERA5-family grid-cell reanalysis, "
    "not station or field thermometers. Grass-level frost can be colder than 2 m air "
    "temperature, so the trigger is a proxy index with basis risk."
)


def fitted_params(name: str) -> Params | None:
    path = PARAM_DIR / f"{name}.json"
    return Params.load(path) if path.exists() else None


def show_quote(quote: dict[str, object]) -> None:
    probability = float(quote["probability"])
    error = float(quote["standard_error"])
    low = max(0.0, probability - 1.96 * error)
    high = min(1.0, probability + 1.96 * error)
    columns = st.columns(4)
    columns[0].metric("Gross premium", f"₹{float(quote['gross_premium']):,.0f}")
    columns[1].metric("Payout probability", f"{probability:.1%}", f"95% MC band {low:.1%}–{high:.1%}")
    columns[2].metric("Monte Carlo SE", f"{error:.2%}")
    columns[3].metric("Variance reduction", f"{float(quote['variance_reduction_factor']):.1f}×")
    st.caption(
        f"Expected loss ₹{float(quote['expected_loss']):,.0f} · "
        f"single-policy CVaR₉₉ ₹{float(quote['single_policy_cvar']):,.0f} · "
        f"{int(quote['paths']):,} paths · loading {float(quote['risk_loading_rate']):.0%} · "
        f"expenses {float(quote['expense_ratio']):.0%} · {quote['model_version']}"
    )


def show_farmer_quote(quote: dict[str, object]) -> None:
    """Show validated quote results in farmer-friendly language."""
    st.markdown("### Your insurance quote")
    with st.container(border=True):
        first = st.columns(3)
        first[0].metric("Insurance premium", f"₹{float(quote['gross_premium']):,.0f}")
        first[1].metric("Potential payout", f"₹{float(quote['sum_insured']):,.0f}")
        first[2].metric("Estimated frost-trigger chance", f"{float(quote['probability']):.1%}")
        second = st.columns(3)
        second[0].metric("Temperature trigger", f"Below {float(quote['threshold_c']):g} °C")
        second[1].metric("Cold nights in a row", str(int(quote['consecutive_nights'])))
        second[2].metric("Coverage period", f"{quote['start']} to {quote['end']}")
        st.info(
            f"Your cover can pay ₹{float(quote['sum_insured']):,.0f} if the daily minimum "
            f"temperature is below {float(quote['threshold_c']):g} °C for "
            f"{int(quote['consecutive_nights'])} nights in a row during this period. "
            "A shorter cold spell does not meet the trigger. The temperature index uses "
            "gridded weather data, which may differ from temperatures in your field."
        )


def quote_explanation_ui(quote: dict[str, object], namespace: str) -> None:
    """Ask a quote-bound Strands explainer, cached for this exact quote."""
    quote_key = hashlib.sha256(
        json.dumps(quote, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    st.markdown("#### Understand My Insurance")
    with st.form(f"quote_explainer_form_{namespace}_{quote_key[:12]}"):
        question = st.text_input(
            "What would you like to understand?",
            placeholder="For example: Why is my premium this high?",
            key=f"quote_explainer_question_{namespace}_{quote_key[:12]}",
        )
        submitted = st.form_submit_button("Explain my quote")
    if submitted and question.strip():
        try:
            from agent.quoter import make_quote_explainer

            cached = st.session_state.get("quote_explainer")
            if not cached or cached.get("quote_key") != quote_key:
                cached = {"quote_key": quote_key, "agent": make_quote_explainer(quote)}
                st.session_state["quote_explainer"] = cached
            response = cached["agent"](question.strip())
            st.session_state["quote_explanation_result"] = {
                "quote_key": quote_key,
                "question": question.strip(),
                "answer": str(response),
            }
        except Exception as error:
            st.session_state["quote_explanation_result"] = {
                "quote_key": quote_key,
                "error": str(error),
            }
    result = st.session_state.get("quote_explanation_result")
    if result and result.get("quote_key") == quote_key:
        if "error" in result:
            st.warning(
                "The explanation assistant is unavailable. Your quote and policy options still work. "
                "Check that Ollama is running and the configured model is installed."
            )
        else:
            st.markdown(f"**You asked:** {result['question']}")
            st.write(result["answer"])


def risk_view() -> None:
    st.subheader("Risk and model diagnostics")
    district = st.selectbox("District", sorted(DISTRICTS), key="risk_district")
    params = fitted_params(district)
    if params is None:
        st.warning(f"No fit yet for {district.title()}. Run `python scripts/fit_all.py --districts {district}` from the project folder.")
        return

    preset = get_district(district)
    start, end = "2027-01-01", "2027-01-20"
    st.markdown("### Frost-risk summary")
    st.caption("This summary uses the dashboard's January 1–20, 2027 scenario. It is a statistical estimate, not a guaranteed forecast.")
    config_cols = st.columns(3)
    threshold = config_cols[0].slider(
        "Trigger temperature (°C)", -2.0, 6.0, float(preset["t_star"]), 0.5,
        key=f"risk_threshold_{district}",
    )
    k = config_cols[1].slider(
        "Consecutive cold nights", 1, 5, int(preset["consecutive_nights"]),
        key=f"risk_nights_{district}",
    )
    sum_insured = config_cols[2].number_input(
        "Potential payout (₹)", min_value=1000, max_value=100000, value=5000, step=500,
        key=f"risk_sum_insured_{district}",
    )
    evt_quote = price(params, start, end, threshold, k, paths=6000, seed=7)
    gaussian_quote = price_gaussian(params, start, end, threshold, k, paths=6000, seed=7)
    quote_pricing = risk.premium(float(evt_quote["probability"]), float(sum_insured))
    probability_cols = st.columns(4)
    probability_cols[0].metric("Selected district", district.title())
    probability_cols[1].metric("Estimated trigger probability", f"{float(evt_quote['probability']):.1%}")
    probability_cols[2].metric("Temperature threshold", f"Below {threshold:g} °C")
    probability_cols[3].metric("Consecutive cold nights", str(k))
    st.info(
        f"For {district.title()}, the model estimates a {float(evt_quote['probability']):.1%} chance of the trigger "
        f"being met from {start} to {end}. This is based on statistical simulations of historical gridded weather "
        "patterns, not a prediction or guarantee for your farm."
    )
    risk_diagnostics: dict[str, object] = {
        "district": district,
        "coverage_period": {"start": start, "end": end},
        "trigger_threshold_c": float(threshold),
        "consecutive_nights": int(k),
        "sum_insured_inr": float(sum_insured),
        "estimated_trigger_probability": float(evt_quote["probability"]),
        "monte_carlo_standard_error": float(evt_quote["standard_error"]),
        "monte_carlo_paths": int(evt_quote["paths"]),
        "gaussian_benchmark_probability": float(gaussian_quote["probability"]),
        "premium_inr": quote_pricing["gross_premium"],
        "expected_loss_inr": quote_pricing["expected_loss"],
        "volatility_loading_inr": quote_pricing["risk_loading"],
        "premium_loading_rate": risk.DEFAULT_RISK_LOADING,
        "expense_allowance_rate": risk.DEFAULT_EXPENSE_RATIO,
        "ou_persistence_phi": float(params.phi),
        "mean_reversion_kappa_per_day": float(params.kappa),
        "gpd_shape_xi": float(params.xi),
        "cold_tail_mass": float(params.tail_mass),
        "gpd_threshold_u": float(params.threshold_u),
        "gpd_scale_beta": float(params.beta_gpd),
        "method": "EVT/GPD innovation simulation; Gaussian result is a benchmark",
        "data_source": "Open-Meteo ERA5-family grid-cell historical Tmin; not field measurements",
    }

    st.markdown("#### How the temperature threshold changes the estimate")
    st.caption(
        "The comparison varies the trigger threshold by ±1 °C around the value above. "
        "All other terms, including the coverage dates, cold-night count, and payout, stay fixed."
    )
    sensitivity_key = json.dumps(
        [district, start, end, float(threshold), int(k), float(sum_insured)], separators=(",", ":")
    )
    if st.button("Calculate threshold comparison", key=f"risk_sensitivity_run_{district}"):
        try:
            with st.spinner("Repricing nearby temperature thresholds…"):
                rows = threshold_sensitivity(
                    district, start, end, threshold, k, float(sum_insured), paths=4000,
                )
            st.session_state["risk_threshold_sensitivity"] = {
                "key": sensitivity_key,
                "rows": rows,
            }
        except (ValueError, OSError, RuntimeError) as error:
            st.error(f"Threshold comparison could not be completed: {error}")
    sensitivity_result = st.session_state.get("risk_threshold_sensitivity")
    if sensitivity_result and sensitivity_result.get("key") == sensitivity_key:
        rows = sensitivity_result["rows"]
        probability_chart = go.Figure(go.Scatter(
            x=[row["threshold_c"] for row in rows],
            y=[row["probability"] for row in rows],
            mode="lines+markers", name="Trigger probability",
        ))
        probability_chart.update_layout(
            title="Estimated frost-trigger probability",
            xaxis_title="Trigger temperature (°C)", yaxis_title="Probability",
            yaxis_tickformat=".0%", height=320,
        )
        premium_chart = go.Figure(go.Scatter(
            x=[row["threshold_c"] for row in rows],
            y=[row["gross_premium"] for row in rows],
            mode="lines+markers", name="Estimated premium",
        ))
        premium_chart.update_layout(
            title="Estimated insurance premium",
            xaxis_title="Trigger temperature (°C)", yaxis_title="Premium (₹)", height=320,
        )
        chart_cols = st.columns(2)
        chart_cols[0].plotly_chart(probability_chart, width="stretch", alt="Trigger probability by temperature threshold")
        chart_cols[1].plotly_chart(premium_chart, width="stretch", alt="Estimated premium by temperature threshold")
        st.caption(
            "A warmer threshold is easier to reach, so the estimated trigger chance and premium will generally rise. "
            "Each point comes from the existing quote calculation; Monte Carlo results can vary slightly."
        )
        risk_diagnostics["threshold_sensitivity"] = rows

    top = st.columns(4)
    top[0].metric("OU persistence φ", f"{params.phi:.3f}")
    top[1].metric("Mean reversion κ", f"{params.kappa:.3f}/day")
    top[2].metric("GPD shape ξ", f"{params.xi:.3f}")
    top[3].metric("Cold-tail mass", f"{params.tail_mass:.1%}")

    cache_path = ROOT / "data" / "cache" / f"{district}.json"
    if cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        daily = payload.get("daily", {})
        dates = daily.get("time", [])
        values = daily.get("temperature_2m_min", [])
        history = pd.DataFrame({"date": pd.to_datetime(dates), "tmin": values}).dropna()
        history["year"] = history["date"].dt.year
        history["winter"] = history["date"].dt.month.isin((11, 12, 1, 2))
        winters = history[history["winter"]]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=winters["date"], y=winters["tmin"], mode="markers",
            marker={"size": 3, "opacity": 0.5, "color": "#78a6c8"},
            name="Daily winter Tmin",
        ))
        fig.update_layout(
            title=f"Historical winter minimum temperatures · {district.title()}",
            xaxis_title="Date", yaxis_title="Tmin (°C)", height=360,
            margin={"l": 20, "r": 20, "t": 55, "b": 20},
        )
        st.plotly_chart(fig, width="stretch", alt="Historical winter daily minimum temperatures")
    else:
        st.info("Historical chart data is not cached for this district yet. Fit the district to fetch its history.")

    left, right = st.columns(2)
    with left:
        x = np.linspace(params.threshold_u, max(params.threshold_u + 0.1, 5.0), 150)
        if abs(params.xi) < 1e-8:
            evt = params.tail_mass * np.exp(-(x - params.threshold_u) / params.beta_gpd)
        else:
            base = 1.0 + params.xi * (x - params.threshold_u) / params.beta_gpd
            evt = np.where(
                base > 0,
                params.tail_mass * np.maximum(base, 1e-300) ** (-1.0 / params.xi),
                0.0,
            )
        fig_tail = go.Figure()
        fig_tail.add_trace(go.Scatter(x=x, y=evt, mode="lines", name="EVT/GPD fitted tail"))
        fig_tail.add_trace(go.Scatter(x=x, y=norm.sf(x), mode="lines", name="Gaussian benchmark"))
        fig_tail.update_yaxes(type="log", title="Exceedance probability")
        fig_tail.update_xaxes(title="Cold anomaly magnitude (winter σ units)")
        fig_tail.update_layout(title="Cold-tail survival", height=340, margin={"l": 20, "r": 20, "t": 55, "b": 20})
        st.plotly_chart(fig_tail, width="stretch", alt="Fitted cold-tail exceedance probability versus Gaussian benchmark")

    with right:
        ratio = evt_quote["probability"] / max(float(gaussian_quote["probability"]), 1 / 6000)
        st.markdown(
            f"**Default contract proof**  \n"
            f"{district.title()}, 1–20 Jan 2027, below {threshold:.1f} °C for {k} nights  \n"
            f"EVT: {float(evt_quote['probability']):.1%} ± {1.96 * float(evt_quote['standard_error']):.1%}  ·  "
            f"Gaussian: {float(gaussian_quote['probability']):.1%}  ·  "
            f"EVT / Gaussian: **{ratio:.1f}×**"
        )
        days, mask = window(start, end)
        uniforms = np.random.default_rng(11).uniform(1e-12, 1 - 1e-12, (800, len(days)))
        paths = params.paths(params.innov(uniforms), days)
        fan = paths[:, mask]
        x_days = pd.to_datetime(days[mask].astype("datetime64[D]").astype(str))
        q05, q25, q50, q75, q95 = np.quantile(fan, (0.05, 0.25, 0.50, 0.75, 0.95), axis=0)
        fig_fan = go.Figure()
        fig_fan.add_trace(go.Scatter(x=x_days, y=q95, mode="lines", line={"width": 0}, showlegend=False))
        fig_fan.add_trace(go.Scatter(x=x_days, y=q05, mode="lines", line={"width": 0}, fill="tonexty", name="5–95%"))
        fig_fan.add_trace(go.Scatter(x=x_days, y=q75, mode="lines", line={"width": 0}, showlegend=False))
        fig_fan.add_trace(go.Scatter(x=x_days, y=q25, mode="lines", line={"width": 0}, fill="tonexty", name="25–75%"))
        fig_fan.add_trace(go.Scatter(x=x_days, y=q50, mode="lines", name="Median"))
        fig_fan.add_hline(y=threshold, line_dash="dash", line_color="#c84630", annotation_text="Trigger")
        fig_fan.update_layout(title="Simulated Tmin fan · EVT innovations", yaxis_title="Tmin (°C)", height=340,
                              margin={"l": 20, "r": 20, "t": 55, "b": 20})
        st.plotly_chart(fig_fan, width="stretch", alt="Simulated daily minimum temperature fan with the contract trigger")

    st.markdown("#### Cold-tail fit uncertainty")
    st.caption(
        "Resample whole November–February seasons and refit the empirical/GPD innovation tail for the "
        "selected trigger and coverage period. Seasonal mean, OU persistence, and variance stay fixed."
    )
    uncertainty_key = f"tail_bootstrap_{district}_{threshold:g}_{k}"
    if st.button("Estimate probability uncertainty", key=f"run_{uncertainty_key}"):
        try:
            with st.spinner("Resampling winter seasons and refitting the cold tail…"):
                frame = load_history(district)
                uncertainty = bootstrap_quote_probability(
                    frame, params, start, end, threshold, k,
                    paths=4000, replicates=100,
                )
                st.session_state[uncertainty_key] = uncertainty
        except (ValueError, RuntimeError, OSError) as error:
            st.error(f"Probability uncertainty estimate could not be completed: {error}")
    uncertainty = st.session_state.get(uncertainty_key)
    if uncertainty:
        low_mc = max(0.0, float(uncertainty["baseline_probability"]) - 1.96 * float(uncertainty["monte_carlo_se"]))
        high_mc = min(1.0, float(uncertainty["baseline_probability"]) + 1.96 * float(uncertainty["monte_carlo_se"]))
        cards = st.columns(3)
        cards[0].metric("Full-fit quote probability", f"{float(uncertainty['baseline_probability']):.2%}")
        cards[1].metric(
            "Winter-block 95% interval",
            f"{float(uncertainty['ci_low']):.2%}–{float(uncertainty['ci_high']):.2%}",
        )
        cards[2].metric("Bootstrap median", f"{float(uncertainty['bootstrap_median']):.2%}")
        st.caption(
            f"{int(uncertainty['winter_seasons'])} winter seasons resampled · "
            f"{int(uncertainty['replicates'])} replicates × {int(uncertainty['paths_per_replicate']):,} paths · "
            f"full-fit Monte Carlo-only 95% band {low_mc:.2%}–{high_mc:.2%}. "
            "The block interval reflects cold-tail fit sensitivity with common random numbers; it holds the "
            "seasonal mean, OU persistence, and variance fit fixed."
        )

    st.divider()
    st.subheader("Walk-forward model validation")
    st.caption(
        "Retrospective 20-day winter windows. Each forecast refits using only data before that winter. "
        "This checks temporal performance against the same reanalysis source, not field accuracy."
    )
    validation_key = f"walk_forward_{district}"
    if st.button("Run validation for this district", key=f"run_{validation_key}"):
        with st.spinner("Refitting past seasons and scoring winter windows…"):
            validation_history = load_history(district)
            preset = get_district(district)
            forecasts = walk_forward_backtest(
                validation_history,
                district,
                float(preset["t_star"]),
                int(preset["consecutive_nights"]),
                paths=4000,
            )
            summary, reliability = score_forecasts(forecasts)
            st.session_state[validation_key] = (forecasts, summary, reliability)
    result = st.session_state.get(validation_key)
    if result:
        forecasts, summary, reliability = result
        score = summary.loc[summary["district"] == district]
        if not score.empty:
            row = score.iloc[0]
            cards = st.columns(4)
            cards[0].metric("Test windows", int(row["windows"]))
            cards[1].metric("Observed triggers", int(row["trigger_count"]))
            cards[2].metric("Brier score", f"{row['brier_score']:.3f}", help="Lower is better for probabilistic forecasts.")
            cards[3].metric("Brier skill vs climatology", f"{row['brier_skill_score']:.1%}", help="Positive means better than the expanding historical-frequency baseline.")
            st.caption(
                f"Observed event rate {row['observed_rate']:.1%} "
                f"(95% Wilson interval {row['observed_rate_ci_low']:.1%}–{row['observed_rate_ci_high']:.1%}) · "
                f"mean forecast {row['mean_forecast_probability']:.1%} · "
                f"mean Monte Carlo SE {row['mean_mc_se']:.2%}. Windows in each winter share the same fitted model."
            )
            if row["trigger_count"] < 10:
                st.warning(
                    "Too few held-out frost triggers for a strong calibration claim. Read these scores as "
                    "screening diagnostics; they do not validate tail pricing or field-level risk."
                )
            district_reliability = reliability.loc[reliability["district"] == district]
            fig_calibration = go.Figure()
            fig_calibration.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration", line={"dash": "dash"}
            ))
            fig_calibration.add_trace(go.Scatter(
                x=district_reliability["mean_forecast_probability"],
                y=district_reliability["observed_rate"],
                mode="markers+lines", name="Backtest bins",
                text=district_reliability["windows"].astype(str) + " windows",
            ))
            fig_calibration.update_layout(
                title="Forecast reliability · equal-count bins",
                xaxis_title="Mean predicted probability", yaxis_title="Observed trigger frequency",
                xaxis={"range": [0, 1]}, yaxis={"range": [0, 1]}, height=340,
            )
            st.plotly_chart(fig_calibration, width="stretch", alt="Observed trigger frequency compared with forecast probability; dashed line marks perfect calibration")
            st.dataframe(
                forecasts[["season", "start", "forecast_probability", "monte_carlo_se", "climatology_probability", "observed_trigger"]],
                width="stretch", hide_index=True,
                alt="Walk-forward contract forecasts and observed triggers by winter window",
            )
            st.download_button(
                "Download walk-forward forecasts", forecasts.to_csv(index=False),
                f"{district}_walk_forward_forecasts.csv", mime="text/csv",
                key=f"download_{validation_key}",
            )

    st.subheader("Grid-to-station basis-risk check")
    st.caption(
        "Upload daily station minimum temperature in °C with columns `date,tmin_c`. "
        "Use a station near the district and check its history and quality flags before interpreting the comparison."
    )
    station_template = "date,tmin_c\n"
    st.download_button(
        "Download station CSV template", station_template, "rabi_shield_station_template.csv",
        mime="text/csv", key=f"basis_template_{district}",
    )
    station_file = st.file_uploader("Station observations (CSV)", type=["csv"], key=f"basis_station_{district}")
    station_frame = None
    if station_file is not None:
        try:
            station_frame = pd.read_csv(station_file)
        except pd.errors.ParserError as error:
            st.error(f"Could not read station CSV: {error}")
    station_metadata = None
    station_ids = {
        "sikar": "IN019131301",
        "churu": "IN019100500",
        "agra": "IN011150300",
        "bathinda": "IN019120700",
        "hisar": "IN006031000",
    }
    if station_frame is None:
        local_station = ROOT / "data" / "stations" / f"{district}-{station_ids[district]}.csv"
        local_metadata = local_station.with_suffix(".metadata.json")
        if local_station.exists():
            station_frame = pd.read_csv(local_station)
            if local_metadata.exists():
                station_metadata = json.loads(local_metadata.read_text(encoding="utf-8"))
    if station_frame is not None and cache_path.exists():
        try:
            grid_series = pd.Series(
                pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(),
                index=pd.to_datetime(dates),
            )
            preset = get_district(district)
            basis, contract_checks = compare_station_basis_risk(
                grid_series, station_frame, float(preset["t_star"]),
                int(preset["consecutive_nights"]),
            )
            cards = st.columns(4)
            cards[0].metric("Matched days", f"{basis['matched_days']:,}")
            cold_bias = float(basis["cold_season_bias_grid_minus_station_c"])
            daily_mismatch = float(basis["cold_season_daily_trigger_disagreement_rate"])
            cards[1].metric("Cold-season bias", f"{cold_bias:+.2f} °C" if np.isfinite(cold_bias) else "Insufficient data")
            cards[2].metric("Cold-season daily mismatch", f"{daily_mismatch:.1%}" if np.isfinite(daily_mismatch) else "Insufficient data")
            contract_rate = basis["contract_trigger_disagreement_rate"]
            cards[3].metric("20-day trigger mismatch", f"{contract_rate:.1%}" if np.isfinite(contract_rate) else "Insufficient data")
            if station_metadata:
                preset = get_district(district)
                lat1, lon1 = np.radians([float(preset["lat"]), float(preset["lon"])])
                lat2, lon2 = np.radians([float(station_metadata["latitude"]), float(station_metadata["longitude"])])
                delta_lat, delta_lon = lat2 - lat1, lon2 - lon1
                distance_km = 6371 * 2 * np.arcsin(np.sqrt(
                    np.sin(delta_lat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2
                ))
                st.caption(
                    f"Station record: {station_metadata['name']} ({station_metadata['station_id']}), "
                    f"about {distance_km:.1f} km from the district point · "
                    f"{station_metadata['first_valid_date']}–{station_metadata['last_valid_date']} · "
                    f"[NOAA GHCN-Daily]({station_metadata['source_url']})."
                )
            st.caption(
                f"Cold-season MAE {basis['cold_season_mae_c']:.2f} °C · overall MAE {basis['mae_c']:.2f} °C · "
                f"RMSE {basis['rmse_c']:.2f} °C · cold-season matched days {basis['cold_season_days']:,} · "
                f"complete 20-day windows {basis['complete_contract_windows']}."
            )
            st.caption("Daily station observation times may differ from the reanalysis grid's local-day aggregation.")
            if basis["complete_contract_windows"] < 50:
                st.warning(
                    "Few complete contract windows are available. Treat event mismatch as a preliminary "
                    "diagnostic, not a stable pricing estimate; missing station days can also bias the sample."
                )
            if not contract_checks.empty:
                st.dataframe(contract_checks, width="stretch", hide_index=True,
                             alt="Grid versus station frost-trigger outcome in complete contract windows")
        except (ValueError, KeyError, pd.errors.ParserError) as error:
            st.error(f"Could not compare station observations: {error}")

    uncertainty = st.session_state.get(uncertainty_key)
    if uncertainty:
        risk_diagnostics["bootstrap_tail_fit_uncertainty"] = {
            "interval_95": [float(uncertainty["ci_low"]), float(uncertainty["ci_high"])],
            "bootstrap_median": float(uncertainty["bootstrap_median"]),
            "winter_seasons": int(uncertainty["winter_seasons"]),
            "replicates": int(uncertainty["replicates"]),
            "monte_carlo_standard_error": float(uncertainty["monte_carlo_se"]),
            "interpretation": "Conditional cold-tail fit sensitivity; mean, OU persistence and variance held fixed",
        }
    validation = st.session_state.get(f"walk_forward_{district}")
    if validation:
        _, validation_summary, _ = validation
        validation_row = validation_summary.loc[validation_summary["district"] == district]
        if not validation_row.empty:
            row = validation_row.iloc[0]
            risk_diagnostics["walk_forward_validation"] = {
                "threshold_c": float(preset["t_star"]),
                "consecutive_nights": int(preset["consecutive_nights"]),
                "windows": int(row["windows"]),
                "observed_triggers": int(row["trigger_count"]),
                "observed_rate": float(row["observed_rate"]),
                "brier_score": float(row["brier_score"]),
                "brier_skill_vs_climatology": float(row["brier_skill_score"]),
                "mean_forecast_probability": float(row["mean_forecast_probability"]),
                "mean_monte_carlo_standard_error": float(row["mean_mc_se"]),
                "source": "Retrospective gridded reanalysis walk-forward windows",
            }

    st.markdown("### Ask AI About Frost Risk")
    st.caption(
        "Ask about the selected district's model results. The assistant interprets the diagnostics shown here; "
        "it does not forecast weather or calculate risk."
    )
    risk_context_key = hashlib.sha256(
        json.dumps(risk_diagnostics, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    with st.form(f"risk_explainer_form_{risk_context_key[:12]}"):
        risk_question = st.text_input(
            "Ask a question about this frost-risk estimate",
            placeholder="For example: What does the cold-tail distribution mean?",
            key=f"risk_explainer_question_{risk_context_key[:12]}",
        )
        ask_risk = st.form_submit_button("Explain these risk results")
    if ask_risk and risk_question.strip():
        try:
            from agent.quoter import make_risk_explainer

            cached_risk_agent = st.session_state.get("risk_explainer_agent")
            if not cached_risk_agent or cached_risk_agent.get("key") != risk_context_key:
                cached_risk_agent = {
                    "key": risk_context_key,
                    "agent": make_risk_explainer(risk_diagnostics),
                }
                st.session_state["risk_explainer_agent"] = cached_risk_agent
            response = cached_risk_agent["agent"](risk_question.strip())
            st.session_state["risk_explanation_result"] = {
                "key": risk_context_key,
                "question": risk_question.strip(),
                "answer": str(response),
            }
        except Exception:
            st.session_state["risk_explanation_result"] = {
                "key": risk_context_key,
                "error": True,
            }
    risk_answer = st.session_state.get("risk_explanation_result")
    if risk_answer and risk_answer.get("key") == risk_context_key:
        if risk_answer.get("error"):
            st.warning(
                "The risk explanation assistant is unavailable. The statistical dashboard still works. "
                "Check that Ollama is running and the configured model is installed."
            )
        else:
            st.markdown(f"**You asked:** {risk_answer['question']}")
            st.write(risk_answer["answer"])

    st.divider()
    st.subheader("Portfolio tail risk and reserve")
    st.caption(
        "Scenario portfolio across the five fitted districts. District trigger events are coupled using "
        "correlations estimated from aligned historical winter innovations. This is a screening estimate, "
        "not a capital recommendation."
    )
    portfolio_counts: dict[str, int] = {}
    portfolio_columns = st.columns(len(DISTRICTS))
    for column, name in zip(portfolio_columns, sorted(DISTRICTS)):
        portfolio_counts[name] = int(column.number_input(
            f"{name.title()} policies", min_value=0, max_value=1000, value=1,
            step=1, key=f"portfolio_count_{name}",
        ))
    insured_per_policy = float(st.number_input(
        "Sum insured per policy (₹)", min_value=1000.0, max_value=100000.0,
        value=5000.0, step=1000.0, key="portfolio_sum_insured",
    ))
    copula_choice = st.selectbox(
        "Dependence scenario", ["Gaussian copula", "t-copula stress (4 df)"],
        key="portfolio_copula",
    )
    portfolio_paths = int(st.select_slider(
        "Paths per simulation replicate", options=[10000, 25000, 50000, 100000], value=50000,
        format_func=lambda value: f"{value:,}", key="portfolio_paths",
    ))
    if st.button("Estimate portfolio reserve", key="run_portfolio_reserve"):
        try:
            active_names = [name for name, count in portfolio_counts.items() if count > 0]
            if not active_names:
                raise ValueError("Select at least one policy in the portfolio")
            with st.spinner("Estimating cross-district dependence and portfolio tail loss…"):
                histories = {name: load_history(name) for name in sorted(DISTRICTS)}
                fitted = {name: fitted_params(name) for name in sorted(DISTRICTS)}
                if any(params is None for params in fitted.values()):
                    raise ValueError("Fit model parameters for all five districts before running the portfolio")
                names, correlation, corr_low, corr_high, matched_days, winter_seasons = risk.bootstrap_weather_correlation(
                    histories, fitted, replicates=300, seed=42,
                )
                quotes = []
                for name in names:
                    preset = get_district(name)
                    quotes.append(quote_contract(
                        name, "2027-01-01", "2027-01-20", float(preset["t_star"]),
                        int(preset["consecutive_nights"]), insured_per_policy, paths=4000,
                    ))
                probabilities = [float(quote["probability"]) for quote in quotes]
                counts = np.array([portfolio_counts[name] for name in names], dtype=float)
                exposures = counts * insured_per_policy
                premiums = counts * np.array([float(quote["gross_premium"]) for quote in quotes])
                copula = "t" if copula_choice.startswith("t-copula") else "gaussian"
                result = risk.portfolio_reserve(
                    probabilities, exposures, premiums, correlation,
                    paths=portfolio_paths, copula=copula,
                )
                st.session_state["portfolio_result"] = {
                    "summary": result,
                    "names": names,
                    "correlation": correlation.tolist(),
                    "correlation_low": corr_low.tolist(),
                    "correlation_high": corr_high.tolist(),
                    "matched_days": matched_days,
                    "winter_seasons": winter_seasons,
                    "quotes": quotes,
                    "counts": counts.tolist(),
                    "insured_per_policy": insured_per_policy,
                }
        except (ValueError, RuntimeError, OSError) as error:
            st.error(f"Portfolio estimate could not be completed: {error}")
    portfolio_result = st.session_state.get("portfolio_result")
    if portfolio_result:
        result = portfolio_result["summary"]
        cards = st.columns(4)
        cards[0].metric("99% portfolio CVaR", f"₹{float(result['cvar']):,.0f}")
        cards[1].metric("Premium total", f"₹{float(result['premium_total']):,.0f}")
        cards[2].metric("Indicative reserve", f"₹{float(result['reserve']):,.0f}")
        cards[3].metric("Reserve / insured", f"{float(result['reserve_ratio']):.1%}")
        st.caption(
            f"CVaR 95% Monte Carlo interval ₹{float(result['cvar_mc_ci_low']):,.0f}–"
            f"₹{float(result['cvar_mc_ci_high']):,.0f}; reserve interval "
            f"₹{float(result['reserve_mc_ci_low']):,.0f}–₹{float(result['reserve_mc_ci_high']):,.0f}. "
            f"These intervals reflect simulation variability only. 99% VaR ₹{float(result['var']):,.0f} · "
            f"mean simulated loss ₹{float(result['mean_loss']):,.0f} · "
            f"{int(result['replicates'])} independent replicates × {int(result['paths_per_replicate']):,} paths · "
            f"{result['copula']} dependence · "
            f"{portfolio_result['matched_days']:,} aligned daily innovations across "
            f"{portfolio_result['winter_seasons']} winter seasons. "
            "Quotes use 4,000 paths each; model, quote, and dependence-estimation uncertainty are not included."
        )
        quote_rows = []
        for name, count, quote in zip(portfolio_result["names"], portfolio_result["counts"], portfolio_result["quotes"]):
            quote_rows.append({
                "district": name.title(),
                "policies": int(count),
                "trigger_probability": float(quote["probability"]),
                "premium_each": float(quote["gross_premium"]),
                "aggregate_exposure": int(count) * float(portfolio_result["insured_per_policy"]),
            })
        st.dataframe(pd.DataFrame(quote_rows), width="stretch", hide_index=True,
                     alt="District quote assumptions and exposures used in the portfolio risk simulation")
        point = np.asarray(portfolio_result["correlation"])
        lower = np.asarray(portfolio_result["correlation_low"])
        upper = np.asarray(portfolio_result["correlation_high"])
        correlation_frame = pd.DataFrame(
            [[f"{point[i, j]:.2f} [{lower[i, j]:.2f}, {upper[i, j]:.2f}]"
              for j in range(len(portfolio_result["names"]))]
             for i in range(len(portfolio_result["names"]))],
            index=portfolio_result["names"], columns=portfolio_result["names"],
        )
        st.markdown("#### Estimated latent Gaussian correlations")
        st.dataframe(
            correlation_frame, width="stretch",
            alt="Point estimates and 95% winter-block bootstrap intervals for cross-district dependence",
        )
        st.caption(
            "Brackets show 95% winter-season block-bootstrap intervals for each latent correlation. "
            "These dependence intervals are diagnostic and are not propagated into the displayed reserve interval."
        )


def quote_view() -> None:
    st.subheader("Quote frost cover")
    left, right = st.columns([1, 1.1])
    with left:
        st.markdown("#### Manual contract")
        district = st.selectbox("Where is your farm located?", sorted(DISTRICTS), key="quote_district")
        preset = get_district(district)
        start = st.date_input(
            "When should your insurance coverage begin?", date(2027, 1, 1), key="quote_start",
            help="Choose the first day you want frost cover to start.",
        )
        end = st.date_input(
            "When should your insurance coverage end?", date(2027, 1, 20), min_value=start,
            max_value=start + timedelta(days=89), key="quote_end",
            help="Coverage can last up to 90 days.",
        )
        threshold = st.slider(
            "What minimum temperature should activate your insurance?",
            -2.0, 6.0, float(preset["t_star"]), 0.5, help="The trigger applies when daily minimum temperature falls below this value.",
        )
        nights = st.slider(
            "For how many consecutive cold nights should the condition hold?",
            1, 5, int(preset["consecutive_nights"]), help="The cold nights must occur one after another.",
        )
        insured = st.number_input(
            "How much insurance coverage do you need? (₹)", min_value=1000, max_value=100000,
            value=5000, step=500, help="This is the potential payout if the trigger is met.",
        )
        with st.expander("Pricing assumptions", expanded=False):
            loading = st.slider("Volatility loading", 0.0, 0.50, 0.15, 0.05, format="%.0f%%")
            expense_ratio = st.slider("Expense allowance", 0.0, 0.30, 0.10, 0.01, format="%.0f%%")
            st.markdown(
                "For a binary payout `L = sum insured × trigger`, the prototype uses "
                "`gross premium = (E[L] + loading × SD(L)) / (1 − expense ratio)`. "
                "These are adjustable demonstration assumptions, not market-calibrated rates."
            )
        if st.button("Price contract", type="primary", width="stretch"):
            try:
                st.session_state["manual_quote"] = quote_contract(
                    district, start.isoformat(), end.isoformat(), threshold, nights, insured,
                    loading=loading, expense_ratio=expense_ratio,
                )
                st.session_state.pop("manual_error", None)
                st.session_state.pop("threshold_sensitivity", None)
            except (ValueError, OSError) as error:
                st.session_state["manual_error"] = str(error)

        existing_quote = st.session_state.get("manual_quote")
        if existing_quote:
            selected_terms = (
                district.strip().lower(), start.isoformat(), end.isoformat(), float(threshold),
                int(nights), float(insured), float(loading), float(expense_ratio),
            )
            quoted_terms = (
                str(existing_quote["district"]), str(existing_quote["start"]), str(existing_quote["end"]),
                float(existing_quote["threshold_c"]), int(existing_quote["consecutive_nights"]),
                float(existing_quote["sum_insured"]), float(existing_quote["risk_loading_rate"]),
                float(existing_quote["expense_ratio"]),
            )
            if selected_terms != quoted_terms:
                st.session_state.pop("manual_quote", None)
                st.session_state.pop("threshold_sensitivity", None)
                st.info("Your selected terms changed. Price the contract again to see an updated quote.")

        if st.session_state.get("manual_error"):
            st.error(st.session_state["manual_error"])
        quote = st.session_state.get("manual_quote")
        if quote:
            show_farmer_quote(quote)
            quote_explanation_ui(quote, "manual")
            with st.expander("Technical quote details"):
                show_quote(quote)
            if st.button("Show ±1 °C threshold sensitivity", key="show_threshold_sensitivity"):
                st.session_state["threshold_sensitivity"] = threshold_sensitivity(
                    str(quote["district"]), str(quote["start"]), str(quote["end"]),
                    float(quote["threshold_c"]), int(quote["consecutive_nights"]),
                    float(quote["sum_insured"]), float(quote["risk_loading_rate"]),
                    float(quote["expense_ratio"]), paths=4000,
                )
            if st.session_state.get("threshold_sensitivity"):
                st.caption("Only the trigger threshold changes; terms and pricing assumptions stay fixed. The same seeded paths are reused.")
                st.dataframe(
                    pd.DataFrame(st.session_state["threshold_sensitivity"]),
                    width="stretch", hide_index=True,
                    alt="How payout probability and gross premium change across nearby frost thresholds",
                )
            if st.button("Bind this local policy", key="bind_manual"):
                policy = store.create_policy(quote, quote, crop=str(quote["crop"]))
                st.session_state.pop("manual_quote", None)
                st.success(f"Bound {policy['policy_id']} locally.")

    with right:
        st.markdown("#### Ask the Strands quoting agent")
        st.caption("Strands is the AWS open-source tool. Model inference will run through local Ollama.")
        if "agent_messages" not in st.session_state:
            st.session_state["agent_messages"] = []
        for entry in st.session_state["agent_messages"]:
            with st.chat_message(entry["role"]):
                st.write(entry["text"])
                if entry.get("quote"):
                    show_quote(entry["quote"])

        prompt = st.chat_input("Ask for a frost cover quote")
        if prompt:
            st.session_state.pop("pending_agent_quote", None)
            st.session_state["agent_messages"].append({"role": "user", "text": prompt})
            with st.chat_message("assistant"):
                try:
                    from agent.quoter import make_agent, quote_summary

                    agent = st.session_state.get("strands_agent")
                    if agent is None:
                        trace: list[dict[str, object]] = []
                        agent = make_agent(trace)
                        st.session_state["strands_agent"] = agent
                        st.session_state["agent_quote_trace"] = trace
                    trace = st.session_state["agent_quote_trace"]
                    trace_length = len(trace)
                    agent(prompt)
                    quote = trace[-1] if len(trace) > trace_length else None
                    response = quote_summary(quote) if quote else (
                        "I couldn't produce a validated quote. Please include district, "
                        "dates, threshold, consecutive nights, and sum insured."
                    )
                    st.write(response)
                    if quote:
                        show_quote(quote)
                        st.session_state["pending_agent_quote"] = quote
                    st.session_state["agent_messages"].append(
                        {"role": "assistant", "text": response, "quote": quote}
                    )
                except Exception as error:
                    message = (
                        "The agent is not available yet. Install and start Ollama, then pull "
                        "the configured model. The manual quote form works independently. "
                        f"Details: {error}"
                    )
                    st.warning(message)
                    st.session_state["agent_messages"].append({"role": "assistant", "text": message})

        pending_quote = st.session_state.get("pending_agent_quote")
        if pending_quote:
            with st.container(border=True):
                show_farmer_quote(pending_quote)
                quote_explanation_ui(pending_quote, "agent")
                st.markdown("#### Review the agent's proposed contract")
                st.write(
                    f"{str(pending_quote['district']).title()} · {pending_quote['start']} to {pending_quote['end']} · "
                    f"below {float(pending_quote['threshold_c']):g} °C for "
                    f"{int(pending_quote['consecutive_nights'])} consecutive nights · "
                    f"sum insured ₹{float(pending_quote['sum_insured']):,.0f}"
                )
                st.caption("Review these extracted terms and the deterministic quote above. Binding is a separate local action.")
                if st.button("Confirm terms and bind this local policy", key="bind_agent_quote", type="primary"):
                    policy = store.create_policy(
                        pending_quote, pending_quote, crop=str(pending_quote["crop"])
                    )
                    st.session_state.pop("pending_agent_quote", None)
                    st.success(f"Confirmed and bound {policy['policy_id']} locally.")


def automated_monitoring_view() -> None:
    st.markdown("### Automated Frost Monitoring")
    st.caption(
        "Open-Meteo Archive supplies historical gridded reanalysis, not verified station observations. "
        "It can show risk and trigger evidence, but stays pending verification and cannot authorize a payout."
    )
    policies = store.list_policies()
    today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
    active = [
        policy for policy in policies
        if policy["status"] == "ACTIVE"
        and date.fromisoformat(str(policy["window_start"])) <= today
        and date.fromisoformat(str(policy["window_end"])) >= today
    ]
    latest = store.latest_monitoring_run()
    latest_success = store.latest_successful_monitoring_run()
    recent = store.recent_monitoring_results(500)
    latest_rows = [row for row in recent if latest_success and row["run_id"] == latest_success["run_id"]]
    qualifying = {str(row["policy_id"]) for row in latest_rows if row["trigger_status"] == "TRIGGER_MET"}
    pending = {
        str(row["policy_id"]) for row in latest_rows
        if row["settlement_status"] in {"PENDING_VERIFICATION", "DRY_RUN_PENDING_VERIFICATION"}
    }
    settlement_count = sum(
        1 for policy in policies for event in store.ledger(str(policy["policy_id"]))
        if event["event_type"] == "PAYOUT"
    )
    latest_observation = max((str(row["observation_date"]) for row in recent), default="—")
    cards = st.columns(6)
    cards[0].metric("Active policies monitored", len(active))
    cards[1].metric("Districts monitored", len({str(policy["district"]) for policy in active}))
    cards[2].metric("Latest successful cycle", str(latest_success["completed_at"]) if latest_success else "None")
    cards[3].metric("Latest observation date", latest_observation)
    cards[4].metric("Qualifying policies", len(qualifying))
    cards[5].metric("Pending verification", len(pending))
    st.caption(f"Recorded settlements in the local payout ledger: {settlement_count}.")
    if latest and latest["status"] != "SUCCEEDED":
        st.warning(
            f"The most recent monitoring cycle is {latest['status'].lower()}. "
            f"Details: {'; '.join(latest.get('errors', [])) or 'no additional error details'}"
        )

    controls = st.columns([1, 1, 1.2])
    district_choice = controls[0].selectbox(
        "District to monitor", ["All districts", *sorted(DISTRICTS)], key="monitor_district",
    )
    dry_run = controls[1].checkbox(
        "Dry-run mode", value=True, key="monitor_dry_run",
        help="Default on. Dry runs record a monitoring audit but do not store weather in policy observations or settle policies.",
    )
    if controls[2].button("Run monitoring now", type="primary", key="run_monitor_now"):
        with st.spinner("Retrieving available daily weather and evaluating active policies…"):
            try:
                result = run_monitoring_cycle(
                    district=None if district_choice == "All districts" else district_choice,
                    dry_run=dry_run,
                )
                st.session_state["monitor_cycle_result"] = result
                st.rerun()
            except Exception as error:
                st.error(f"Monitoring could not start: {error}")
    result = st.session_state.get("monitor_cycle_result")
    if result:
        if result["errors"]:
            st.warning(f"Monitoring finished with {len(result['errors'])} district error(s): " + "; ".join(result["errors"]))
        else:
            st.success(
                f"Monitoring cycle {result['status'].lower()}: {result['policies_monitored']} active policies "
                f"across {result['districts_monitored']} district(s); "
                f"{len(result['qualifying_policy_ids'])} qualifying, "
                f"{len(result['pending_verification_policy_ids'])} pending verification, "
                f"{len(result['settled_policy_ids'])} newly settled."
            )
        if result["pending_verification_policy_ids"]:
            st.info(
                "A trigger pattern was found in this source, but it is not approved verified observation data. "
                "No payout was authorized; review the cases against the policy's permitted evidence source."
            )

    st.markdown("#### Recent observations and trigger evaluation")
    if recent:
        display = pd.DataFrame(recent)
        display = display.rename(columns={
            "policy_id": "Policy ID", "district": "District", "observation_date": "Observation date",
            "tmin": "Minimum temperature (°C)", "threshold_c": "Trigger threshold (°C)",
            "consecutive_nights": "Consecutive qualifying nights", "trigger_status": "Trigger status",
            "weather_source": "Weather source", "settlement_status": "Settlement status",
        })
        st.dataframe(
            display[["Policy ID", "District", "Observation date", "Minimum temperature (°C)",
                     "Trigger threshold (°C)", "Consecutive qualifying nights", "Trigger status",
                     "Weather source", "Settlement status"]],
            width="stretch", hide_index=True,
            alt="Actual monitoring observations, deterministic trigger streaks, and settlement status",
        )
    else:
        st.caption("No automated monitoring observations have been recorded yet.")

    st.markdown("#### Ask AI About Weather Monitoring")
    st.caption("The Strands assistant explains the latest database snapshot; it cannot fetch weather or change a trigger or payout.")
    question = st.text_input("Question about monitoring", key="monitor_ai_question")
    snapshot = {
            "latest_cycle": latest_success,
        "active_policies_in_coverage": [
            {"policy_id": p["policy_id"], "district": p["district"], "window_start": p["window_start"],
             "window_end": p["window_end"], "threshold_c": p["threshold_c"],
             "consecutive_nights": p["consecutive_nights"], "status": p["status"]}
            for p in active
        ],
        "latest_cycle_results": latest_rows[:100],
    }
    snapshot_key = hashlib.sha256(json.dumps(snapshot, sort_keys=True, default=str).encode()).hexdigest()
    if st.button("Explain monitoring results", key="monitor_ai_ask", disabled=not question.strip()):
        try:
            from agent.quoter import make_monitoring_explainer, safe_monitoring_response

            explainer = st.session_state.get("monitor_explainer")
            if explainer is None or st.session_state.get("monitor_explainer_key") != snapshot_key:
                explainer = make_monitoring_explainer(snapshot)
                st.session_state["monitor_explainer"] = explainer
                st.session_state["monitor_explainer_key"] = snapshot_key
            with st.spinner("Explaining the latest monitoring results…"):
                answer = safe_monitoring_response(explainer, question)
            st.session_state["monitor_ai_answer"] = answer
            st.session_state["monitor_ai_answer_key"] = snapshot_key
        except Exception as error:
            st.session_state["monitor_ai_answer"] = (
                "The monitoring assistant is unavailable. Weather monitoring and deterministic trigger evaluation "
                f"remain available. Details: {error}"
            )
            st.session_state["monitor_ai_answer_key"] = snapshot_key
    if st.session_state.get("monitor_ai_answer") and st.session_state.get("monitor_ai_answer_key") == snapshot_key:
        st.info(st.session_state["monitor_ai_answer"])


def oracle_view() -> None:
    st.subheader("Local policy oracle")
    automated_monitoring_view()
    st.divider()
    policies = store.list_policies()
    if not policies:
        st.info("No local policies yet. Create one in the Quote view.")
        return
    frame = pd.DataFrame(policies)
    metrics = st.columns(3)
    metrics[0].metric("Active", int((frame["status"] == "ACTIVE").sum()))
    metrics[1].metric("Paid", int((frame["status"] == "PAID").sum()))
    paid = frame.loc[frame["status"] == "PAID", "sum_insured"].astype(float).sum()
    metrics[2].metric("Paid out", f"₹{paid:,.0f}")
    st.dataframe(
        frame[["policy_id", "district", "crop", "window_start", "window_end", "threshold_c",
               "consecutive_nights", "sum_insured", "premium", "risk_loading_rate", "expense_ratio", "status"]],
        width="stretch",
        hide_index=True,
        alt="Local policy terms, pricing assumptions, premiums, and statuses",
    )

    policy_id = st.selectbox("Policy to inspect", frame["policy_id"].tolist(), key="oracle_policy")
    policy = store.get_policy(policy_id)
    if policy is None:
        st.error("The selected local policy could not be loaded.")
        return
    active = policy["status"] == "ACTIVE"
    if not active:
        st.caption("This policy is no longer active. Its observations and ledger remain available for inspection.")
    else:
        st.markdown("#### Record an observation")
        with st.form(f"record_observation_{policy_id}"):
            observed_date = st.date_input(
                "Observation date",
                value=date.fromisoformat(str(policy["window_start"])),
                min_value=date.fromisoformat(str(policy["window_start"])),
                max_value=date.fromisoformat(str(policy["window_end"])),
            )
            observed_tmin = st.number_input("Daily minimum temperature (°C)", min_value=-80.0, max_value=70.0, value=0.0, step=0.1)
            submitted = st.form_submit_button("Record manual observation")
        if submitted:
            try:
                store.record_observation(policy_id, observed_date.isoformat(), observed_tmin, "manual")
                result = store.settle_policy(policy_id)
                if result["paid"]:
                    st.success(f"Trigger met on {result['trigger_date']}; payout ₹{float(result['amount']):,.0f} recorded.")
                else:
                    st.info("Observation recorded. The policy remains active until its trigger is met.")
            except ValueError as error:
                st.error(str(error))
        if st.button("Inject demo cold wave", key="inject_cold_wave", type="primary"):
            try:
                result = store.simulate_cold_wave(policy_id, delta_c=1.4)
                if result["paid"]:
                    st.success(f"Simulated trigger met on {result['trigger_date']}; payout ₹{float(result['amount']):,.0f} recorded.")
                else:
                    st.info("Demo observations were recorded; the required consecutive-night trigger was not met.")
            except ValueError as error:
                st.error(str(error))

    policy = store.get_policy(policy_id) or policy
    active = policy["status"] == "ACTIVE"
    try:
        evaluation = store.evaluate_policy(policy_id)
        if evaluation["triggered"]:
            st.success(
                f"Trigger met on {evaluation['trigger_date']}: at least "
                f"{evaluation['required_consecutive_nights']} consecutive recorded Tmin values were below "
                f"{float(policy['threshold_c']):g} °C. Policy status: {policy['status']}."
            )
        elif active:
            st.info(
                f"No payout trigger yet. Longest observed cold run: "
                f"{evaluation['longest_cold_run']} / {evaluation['required_consecutive_nights']} nights. "
                f"{evaluation['missing_days']} window days have no observation; missing days reset a streak "
                "and are not treated as warm readings."
            )
        st.markdown("#### Trigger evaluation by date")
        st.dataframe(
            pd.DataFrame(evaluation["daily"]), width="stretch", hide_index=True,
            alt="Daily observations, their source, threshold result, and current consecutive-night streak",
        )
    except ValueError as error:
        st.error(str(error))

    events = store.ledger(policy_id)
    if events:
        st.markdown("#### Policy ledger")
        st.dataframe(pd.DataFrame(events), width="stretch", hide_index=True,
                     alt="Recorded observations and payout events for the selected local policy")
    else:
        st.caption("The ledger is empty for this policy.")


risk_tab, quote_tab, oracle_tab = st.tabs(
    ["1 · Risk & diagnostics", "2 · Quote & agent", "3 · Live oracle"],
    on_change="rerun",
)
if risk_tab.open:
    with risk_tab:
        risk_view()
if quote_tab.open:
    with quote_tab:
        quote_view()
if oracle_tab.open:
    with oracle_tab:
        oracle_view()
