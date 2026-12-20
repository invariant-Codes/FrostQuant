"""Local Strands agent that turns a natural-language request into a quote."""

from __future__ import annotations

import json
import os

from strands import Agent, tool
from strands.models.ollama import OllamaModel

from frostquant.quotes import quote_contract


def quote_summary(quote: dict[str, object]) -> str:
    """Format a safe user-facing summary from deterministic tool output."""
    return (
        f"Rabi Shield calculated a gross premium of ₹{float(quote['gross_premium']):,.0f} "
        f"for ₹{float(quote['sum_insured']):,.0f} of {str(quote['crop']).lower()} cover in "
        f"{str(quote['district']).title()} from {quote['start']} to {quote['end']}. "
        f"The trigger is below {float(quote['threshold_c']):g} °C for "
        f"{int(quote['consecutive_nights'])} consecutive nights. "
        f"Estimated trigger probability: {float(quote['probability']):.1%} "
        f"(Monte Carlo standard error {float(quote['standard_error']):.2%}, "
        f"variance reduction {float(quote['variance_reduction_factor']):.2f}× over plain Monte Carlo). "
        f"Pricing assumptions: {float(quote['risk_loading_rate']):.0%} volatility loading and "
        f"{float(quote['expense_ratio']):.0%} expense allowance. "
        "The index is based on grid-cell reanalysis, so field temperatures can differ (basis risk)."
    )


def _quote_tool(trace: list[dict[str, object]]):
    @tool
    def quote_frost_cover(
        district: str,
        start_date: str,
        end_date: str,
        threshold_c: float,
        consecutive_nights: int,
        sum_insured_inr: float,
    ) -> dict[str, object]:
        """Calculate a quote after all contract terms have been stated or confirmed.

        Dates must use YYYY-MM-DD. Supported districts are Agra, Bathinda, Churu,
        Hisar, and Sikar. Coverage must be at most 90 days and sum insured
        ₹1,000–₹100,000. Pricing assumptions are fixed by the product, not by the model.
        """
        quote = quote_contract(
            district=district,
            start=start_date,
            end=end_date,
            threshold_c=threshold_c,
            consecutive_nights=consecutive_nights,
            sum_insured=sum_insured_inr,
        )
        trace.append(quote)
        return quote

    return quote_frost_cover


def make_agent(trace: list[dict[str, object]] | None = None) -> Agent:
    """Create a Strands agent backed by an Ollama model on localhost."""
    quote_trace = trace if trace is not None else []
    host = os.environ.get("FQ_OLLAMA_HOST", "http://127.0.0.1:11434")
    model_id = os.environ.get("FQ_OLLAMA_MODEL", "qwen2.5:3b-instruct")
    model = OllamaModel(host=host, model_id=model_id, temperature=0.0)
    return Agent(
        model=model,
        tools=[_quote_tool(quote_trace)],
        system_prompt=(
            "You are Rabi Shield's local frost-cover quoting assistant. Extract the district, "
            "dates, temperature threshold, consecutive-night count, and insured amount from "
            "the user's request. The district, both dates, threshold, consecutive-night count, "
            "and insured amount must all be explicit or confirmed by the user. Never guess, "
            "fill a missing value with a default, or silently alter a term; ask one short "
            "clarification first. Call quote_frost_cover only after all six terms are confirmed. "
            "The UI will ask the user to confirm the displayed terms before binding. Never invent a price or probability. "
            "Summarize only values returned by the tool. `loss_standard_deviation` is in INR, "
            "not a probability deviation. `risk_loading` prices payout volatility; do not call it "
            "a basis-risk charge. Explain basis risk separately as the difference between a "
            "grid-cell proxy index and field temperatures. Do not describe single-policy CVaR "
            "as a portfolio reserve."
        ),
    )


def make_quote_explainer(quote: dict[str, object]) -> Agent:
    """Create a read-only Strands explainer grounded in one validated quote."""
    host = os.environ.get("FQ_OLLAMA_HOST", "http://127.0.0.1:11434")
    model_id = os.environ.get("FQ_OLLAMA_MODEL", "qwen2.5:3b-instruct")
    model = OllamaModel(host=host, model_id=model_id, temperature=0.0)
    grounded_values = {
        key: quote[key] for key in (
            "district", "crop", "state", "start", "end", "threshold_c",
            "consecutive_nights", "sum_insured", "probability", "gross_premium",
            "expected_loss", "risk_loading", "expense_ratio", "risk_loading_rate",
            "single_policy_cvar", "standard_error",
        ) if key in quote
    }
    return Agent(
        model=model,
        system_prompt=(
            "You explain a frost insurance quote to a farmer in simple, short language. "
            "The following JSON is the complete, authoritative quote for this request: "
            f"{json.dumps(grounded_values, ensure_ascii=False, sort_keys=True)}. "
            "Answer the farmer's question using only those figures and contract terms. "
            "Do not calculate, estimate, change, or invent any financial or probability values. "
            "If a requested value is absent, say it is not available in this quote. "
            "Explain that payout is the sum insured if the stated trigger is met; one cold night "
            "alone does not activate a multi-night trigger. Distinguish estimated probability "
            "from certainty, and mention the grid-temperature proxy and field basis risk when relevant."
        ),
    )


def make_risk_explainer(diagnostics: dict[str, object]) -> Agent:
    """Create a read-only Strands explainer grounded in current risk diagnostics."""
    host = os.environ.get("FQ_OLLAMA_HOST", "http://127.0.0.1:11434")
    model_id = os.environ.get("FQ_OLLAMA_MODEL", "qwen2.5:3b-instruct")
    model = OllamaModel(host=host, model_id=model_id, temperature=0.0)
    return Agent(
        model=model,
        system_prompt=(
            "You explain frost-risk diagnostics to farmers and non-technical users in plain language. "
            "Use only the following current, authoritative diagnostic snapshot; do not calculate, "
            "estimate, or invent any numerical result: "
            f"{json.dumps(diagnostics, ensure_ascii=False, sort_keys=True, default=str)}. "
            "Explain concepts simply and distinguish historical observations, simulated outputs, "
            "Monte Carlo simulation noise, bootstrap tail-fit sensitivity, broader model limitations, "
            "and real-world weather uncertainty. Do not present simulations as forecasts or guarantees. "
            "If a requested diagnostic is absent, say it is unavailable in this dashboard snapshot. "
            "Mention that backtests use gridded reanalysis and may have few frost events when relevant."
        ),
    )


def make_monitoring_explainer(snapshot: dict[str, object]) -> Agent:
    """Explain a read-only snapshot of persisted weather-monitoring results."""
    host = os.environ.get("FQ_OLLAMA_HOST", "http://127.0.0.1:11434")
    model_id = os.environ.get("FQ_OLLAMA_MODEL", "qwen2.5:3b-instruct")
    model = OllamaModel(host=host, model_id=model_id, temperature=0.0)
    return Agent(
        model=model,
        system_prompt=(
            "You explain Rabi Shield weather-monitoring results in plain language. "
            "Use only this read-only snapshot from the application's database: "
            f"{json.dumps(snapshot, ensure_ascii=False, sort_keys=True, default=str)}. "
            "Do not fetch or invent weather, recalculate triggers, decide eligibility, or authorize payments. "
            "Explain what the deterministic result says and distinguish forecasts, historical reanalysis, "
            "verified observations, dry runs, and pending verification. If a fact is absent, say it is unavailable."
        ),
    )


def safe_monitoring_response(agent: Agent, question: str) -> str:
    """Keep local Ollama failures from interrupting monitoring or the UI."""
    try:
        return str(agent(question))
    except Exception as error:
        return (
            "The monitoring assistant is unavailable. Weather monitoring and deterministic trigger evaluation "
            f"remain available. Details: {error}"
        )

