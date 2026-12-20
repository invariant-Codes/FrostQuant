"""One-shot automated weather monitoring and trigger evaluation service.

Schedule ``python -m backend.frostquant.monitor`` with Task Scheduler or cron.
The Streamlit process does not run a background scheduler.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import argparse
import json
import logging
import math
import os
import uuid
from zoneinfo import ZoneInfo

from . import store
from .weather_monitor import WeatherProvider, configured_weather_provider

LOGGER = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def approved_settlement_sources() -> set[str]:
    """Return explicitly configured source IDs; unset means no auto settlement."""
    configured = os.environ.get("FQ_WEATHER_SETTLEMENT_SOURCES", "")
    return {part.strip() for part in configured.split(",") if part.strip()}


def _validate_observations(observations, *, district: str, start: date, end: date):
    """Validate every provider adapter's output before trigger evaluation/storage."""
    if not isinstance(observations, list):
        raise ValueError("weather provider must return a list of observations")
    valid_types = {
        "historical_reanalysis", "forecast", "verified_observation",
        "manual_observation", "simulated_observation", "weather_observation",
    }
    seen: set[str] = set()
    for observation in observations:
        try:
            observed_day = date.fromisoformat(observation.date)
            temperature = float(observation.tmin_c)
            source = observation.source
            data_type = observation.data_type
            timestamp = datetime.fromisoformat(observation.retrieved_at.replace("Z", "+00:00"))
            provenance = observation.provenance
        except (AttributeError, TypeError, ValueError) as error:
            raise ValueError(f"malformed weather observation for {district}: {error}") from error
        if not start <= observed_day <= end:
            raise ValueError(f"weather observation date {observed_day} is outside the requested range")
        if observed_day.isoformat() in seen:
            raise ValueError(f"weather provider returned duplicate date {observed_day}")
        seen.add(observed_day.isoformat())
        if not math.isfinite(temperature) or not -80 <= temperature <= 70:
            raise ValueError(f"weather temperature for {observed_day} is outside the supported Celsius range")
        if not isinstance(source, str) or not source or len(source) > 100:
            raise ValueError("weather source must be a non-empty identifier of at most 100 characters")
        if data_type not in valid_types:
            raise ValueError(f"unsupported weather data type {data_type!r}")
        if timestamp.tzinfo is None:
            raise ValueError("weather retrieval timestamp must include a timezone")
        if not isinstance(provenance, dict):
            raise ValueError("weather provenance must be an object")
    return sorted(observations, key=lambda item: item.date)


def run_monitoring_cycle(
    *,
    district: str | None = None,
    dry_run: bool = True,
    as_of: date | None = None,
    provider: WeatherProvider | None = None,
    settlement_sources: set[str] | None = None,
) -> dict[str, object]:
    """Fetch and evaluate current active policies, isolating district failures.

    Automated settlement requires all three conditions: this is not a dry run,
    the source is explicitly allow-listed, and its data type is
    ``verified_observation``. Forecasts and historical reanalysis can never pay.
    """
    today = as_of or datetime.now(ZoneInfo("Asia/Kolkata")).date()
    selected_district = district.strip().lower() if district else None
    if selected_district:
        # Validate the district before touching the database or making a request.
        from .districts import get_district
        get_district(selected_district)
    source_allowlist = approved_settlement_sources() if settlement_sources is None else set(settlement_sources)
    weather = provider or configured_weather_provider()
    run_id, started_at = uuid.uuid4().hex, _now()
    store.start_monitoring_run(
        run_id, started_at=started_at, dry_run=dry_run, district=selected_district,
    )
    if not dry_run:
        store.expire_policies(today)
    all_policies = store.list_policies()
    policies = [
        policy for policy in all_policies
        if policy["status"] == "ACTIVE"
        and (selected_district is None or str(policy["district"]).lower() == selected_district)
        and date.fromisoformat(str(policy["window_start"])) <= today
        and date.fromisoformat(str(policy["window_end"])) >= today
    ]
    grouped: dict[str, list[dict[str, object]]] = {}
    for policy in policies:
        grouped.setdefault(str(policy["district"]).lower(), []).append(policy)

    errors: list[str] = []
    rows: list[dict[str, object]] = []
    qualifying_ids: set[str] = set()
    pending_ids: set[str] = set()
    settled_ids: set[str] = set()
    latest_observation: str | None = None
    for name, district_policies in grouped.items():
        recheck_days = int(getattr(weather, "recheck_days", 0))
        policy_fetch_start: dict[str, date] = {}
        persisted_by_policy: dict[str, list[dict[str, object]]] = {}
        for policy in district_policies:
            policy_id = str(policy["policy_id"])
            policy_start = date.fromisoformat(str(policy["window_start"]))
            existing = [] if dry_run else store.policy_observations(policy_id, weather.source)
            persisted_by_policy[policy_id] = existing
            if existing:
                latest_saved = max(date.fromisoformat(str(row["event_date"])) for row in existing)
                policy_fetch_start[policy_id] = max(
                    policy_start, latest_saved - timedelta(days=recheck_days) + timedelta(days=1),
                )
            else:
                policy_fetch_start[policy_id] = policy_start
        start = min(policy_fetch_start.values())
        delay_days = int(getattr(weather, "availability_delay_days", 0))
        end = min(
            max(date.fromisoformat(str(p["window_end"])) for p in district_policies),
            today - timedelta(days=max(1, delay_days)),
        )
        if end < start:
            observations = []  # No new complete daily values are currently available.
        else:
            try:
                observations = _validate_observations(
                    weather.fetch_daily_minimums(name, start, end),
                    district=name, start=start, end=end,
                )
            except Exception as error:
                message = f"{name}: {type(error).__name__}: {error}"
                LOGGER.exception("District monitoring failed for %s", name)
                errors.append(message)
                continue
        for policy in district_policies:
            policy_start = date.fromisoformat(str(policy["window_start"]))
            policy_end = date.fromisoformat(str(policy["window_end"]))
            applicable = [
                obs for obs in observations
                if policy_start <= date.fromisoformat(obs.date) <= policy_end
                and date.fromisoformat(obs.date) < today
            ]
            snapshot = [
                {"date": row["event_date"], "tmin_c": row["tmin"], "source": row["source"],
                 "data_type": row["data_type"]}
                for row in persisted_by_policy[str(policy["policy_id"])]
                if policy_start <= date.fromisoformat(str(row["event_date"])) <= policy_end
            ]
            existing_by_date = {str(row["event_date"]): row for row in snapshot}
            for obs in applicable:
                existing_by_date[obs.date] = {
                    "date": obs.date, "tmin_c": obs.tmin_c, "source": obs.source,
                    "data_type": obs.data_type,
                }
            snapshot = [existing_by_date[key] for key in sorted(existing_by_date)]
            evaluation = store.evaluate_observations(policy, snapshot)
            trigger_date = evaluation.get("trigger_date")
            triggered = bool(evaluation.get("triggered"))
            if triggered:
                qualifying_ids.add(str(policy["policy_id"]))
            if not dry_run:
                try:
                    for obs in applicable:
                        if obs.data_type != "forecast":
                            store.record_observation(
                                str(policy["policy_id"]), obs.date, obs.tmin_c, obs.source,
                                data_type=obs.data_type, retrieved_at=obs.retrieved_at,
                                provenance=obs.provenance,
                            )
                except Exception as error:
                    errors.append(f"{policy['policy_id']}: observation storage failed: {error}")
                    continue
            source_ids = {str(item["source"]) for item in snapshot}
            can_settle = (
                not dry_run and triggered and bool(source_ids)
                and source_ids.issubset(source_allowlist)
                and all(item["data_type"] == "verified_observation" for item in snapshot)
            )
            settlement_status = "NO_TRIGGER"
            if dry_run and triggered:
                if not can_settle:
                    settlement_status = "DRY_RUN_PENDING_VERIFICATION"
                    pending_ids.add(str(policy["policy_id"]))
                else:
                    settlement_status = "DRY_RUN"
            elif triggered and not can_settle:
                settlement_status = "PENDING_VERIFICATION"
                pending_ids.add(str(policy["policy_id"]))
            elif can_settle:
                try:
                    settlement = store.settle_policy(
                        str(policy["policy_id"]),
                        allowed_sources=source_ids,
                        payout_source=f"automated:{','.join(sorted(source_ids))}",
                        require_verified_observations=True,
                    )
                    if settlement.get("paid"):
                        settlement_status = "SETTLED"
                        settled_ids.add(str(policy["policy_id"]))
                    elif settlement.get("status") == "PAID":
                        settlement_status = "ALREADY_SETTLED"
                    else:
                        settlement_status = "NO_TRIGGER"
                except Exception as error:
                    settlement_status = "SETTLEMENT_ERROR"
                    errors.append(f"{policy['policy_id']}: settlement failed: {error}")

            day_streaks = {
                str(day["date"]): int(day["consecutive_cold_nights"])
                for day in evaluation["daily"]
            }
            for obs in applicable:
                met_by_date = bool(trigger_date and obs.date >= str(trigger_date))
                result = {
                    "run_id": run_id,
                    "policy_id": str(policy["policy_id"]),
                    "district": str(policy["district"]),
                    "observation_date": obs.date,
                    "tmin_c": obs.tmin_c,
                    "threshold_c": float(policy["threshold_c"]),
                    "consecutive_nights": day_streaks.get(obs.date, 0),
                    "trigger_status": "TRIGGER_MET" if met_by_date else "NOT_MET",
                    "weather_source": obs.source,
                    "data_type": obs.data_type,
                    "settlement_status": settlement_status,
                    "retrieved_at": obs.retrieved_at,
                    "provenance": obs.provenance,
                }
                try:
                    store.record_monitoring_result(result)
                    rows.append(result)
                    latest_observation = max(latest_observation or obs.date, obs.date)
                except Exception as error:
                    errors.append(f"{policy['policy_id']}: monitoring history write failed: {error}")

    status = "FAILED" if errors and not rows else "PARTIAL" if errors else "SUCCEEDED"
    completed_at = _now()
    store.finish_monitoring_run(run_id, completed_at=completed_at, status=status, errors=errors)
    return {
        "run_id": run_id,
        "started_at": started_at,
        "completed_at": completed_at,
        "status": status,
        "dry_run": dry_run,
        "policies_monitored": len(policies),
        "districts_monitored": len(grouped),
        "latest_observation_date": latest_observation,
        "qualifying_policy_ids": sorted(qualifying_ids),
        "pending_verification_policy_ids": sorted(pending_ids),
        "settled_policy_ids": sorted(settled_ids),
        "results": rows,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one Rabi Shield weather-monitoring cycle")
    parser.add_argument("--district", help="Monitor only one configured district")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate and log results without storing weather observations or settling")
    parser.add_argument("--live", action="store_true", help="Store observations; settlement still requires an approved verified source")
    args = parser.parse_args(argv)
    if args.dry_run and args.live:
        parser.error("choose either --dry-run or --live")
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
    # Safe default is dry run. --live records weather observations but cannot
    # authorize settlement with the default historical-reanalysis provider.
    try:
        result = run_monitoring_cycle(district=args.district, dry_run=not args.live)
    except Exception as error:
        LOGGER.exception("Monitoring cycle failed")
        print(json.dumps({"status": "FAILED", "error": str(error)}))
        return 1
    print(json.dumps(result, ensure_ascii=False, default=str))
    return 1 if result["status"] == "FAILED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
