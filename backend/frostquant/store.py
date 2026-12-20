"""SQLite-backed policy store for the local-first demo."""

from __future__ import annotations

from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import os
from pathlib import Path
import sqlite3
import uuid
import json
import math


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_PATH = Path(os.environ.get("FQ_DB_PATH", PROJECT_ROOT / "data" / "frostquant.sqlite3"))


def connect(path: str | Path = DATABASE_PATH) -> sqlite3.Connection:
    """Open the local database and create its schema if needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(target, timeout=10, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS policies (
            policy_id TEXT PRIMARY KEY,
            district TEXT NOT NULL,
            crop TEXT NOT NULL,
            window_start TEXT NOT NULL,
            window_end TEXT NOT NULL,
            threshold_c REAL NOT NULL,
            consecutive_nights INTEGER NOT NULL,
            sum_insured REAL NOT NULL,
            premium REAL NOT NULL,
            probability REAL NOT NULL,
            standard_error REAL NOT NULL,
            risk_loading_rate REAL NOT NULL DEFAULT 0.15,
            expense_ratio REAL NOT NULL DEFAULT 0.10,
            status TEXT NOT NULL CHECK (status IN ('ACTIVE', 'PAID', 'EXPIRED')),
            model_version TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS payout_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            policy_id TEXT NOT NULL REFERENCES policies(policy_id),
            event_date TEXT NOT NULL,
            event_type TEXT NOT NULL CHECK (event_type IN ('OBS', 'PAYOUT')),
            tmin REAL,
            source TEXT NOT NULL,
            amount REAL,
            trigger_date TEXT,
            created_at TEXT NOT NULL,
            UNIQUE (policy_id, event_date, event_type, source)
        );
        CREATE TABLE IF NOT EXISTS monitoring_runs (
            run_id TEXT PRIMARY KEY,
            started_at TEXT NOT NULL,
            completed_at TEXT,
            status TEXT NOT NULL,
            dry_run INTEGER NOT NULL,
            district_filter TEXT,
            error_summary TEXT
        );
        CREATE TABLE IF NOT EXISTS monitoring_results (
            result_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL REFERENCES monitoring_runs(run_id),
            policy_id TEXT NOT NULL REFERENCES policies(policy_id),
            district TEXT NOT NULL,
            observation_date TEXT NOT NULL,
            tmin REAL NOT NULL,
            threshold_c REAL NOT NULL,
            consecutive_nights INTEGER NOT NULL,
            trigger_status TEXT NOT NULL,
            weather_source TEXT NOT NULL,
            data_type TEXT NOT NULL,
            settlement_status TEXT NOT NULL,
            retrieved_at TEXT NOT NULL,
            provenance_json TEXT NOT NULL,
            UNIQUE (run_id, policy_id, observation_date)
        );
        CREATE INDEX IF NOT EXISTS idx_payout_events_policy
            ON payout_events(policy_id, event_date, event_type);
        """
    )
    policy_columns = {str(row["name"]) for row in connection.execute("PRAGMA table_info(policies)")}
    if "risk_loading_rate" not in policy_columns:
        connection.execute("ALTER TABLE policies ADD COLUMN risk_loading_rate REAL NOT NULL DEFAULT 0.15")
    if "expense_ratio" not in policy_columns:
        connection.execute("ALTER TABLE policies ADD COLUMN expense_ratio REAL NOT NULL DEFAULT 0.10")
    event_columns = {str(row["name"]) for row in connection.execute("PRAGMA table_info(payout_events)")}
    for name, declaration in (
        ("data_type", "TEXT NOT NULL DEFAULT 'manual_observation'"),
        ("retrieved_at", "TEXT"),
        ("provenance_json", "TEXT NOT NULL DEFAULT '{}'"),
    ):
        if name not in event_columns:
            connection.execute(f"ALTER TABLE payout_events ADD COLUMN {name} {declaration}")
    return connection


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def create_policy(
    terms: dict[str, object],
    quote: dict[str, float | int],
    crop: str,
    model_version: str = "local-v1",
) -> dict[str, object]:
    """Persist a quoted contract locally as ACTIVE."""
    quote_terms = {
        "district": str(terms["district"]).strip().lower() == str(quote["district"]).strip().lower(),
        "start": str(terms["start"]) == str(quote["start"]),
        "end": str(terms["end"]) == str(quote["end"]),
        "threshold_c": float(terms["threshold_c"]) == float(quote["threshold_c"]),
        "consecutive_nights": int(terms["consecutive_nights"]) == int(quote["consecutive_nights"]),
        "sum_insured": float(terms["sum_insured"]) == float(quote["sum_insured"]),
    }
    if not all(quote_terms.values()):
        different = ", ".join(name for name, matches in quote_terms.items() if not matches)
        raise ValueError(f"policy terms do not match the priced quote: {different}")
    policy_id = f"{str(terms['district']).lower()}-{uuid.uuid4().hex[:8]}"
    timestamp = _now()
    values = (
        policy_id,
        str(terms["district"]).lower(),
        crop,
        str(terms["start"]),
        str(terms["end"]),
        float(terms["threshold_c"]),
        int(terms["consecutive_nights"]),
        float(terms["sum_insured"]),
        float(quote["gross_premium"]),
        float(quote["probability"]),
        float(quote["standard_error"]),
        float(quote.get("risk_loading_rate", 0.15)),
        float(quote.get("expense_ratio", 0.10)),
        "ACTIVE",
        model_version,
        timestamp,
        timestamp,
    )
    with closing(connect()) as connection:
        connection.execute(
            """INSERT INTO policies (
                policy_id, district, crop, window_start, window_end, threshold_c,
                consecutive_nights, sum_insured, premium, probability,
                standard_error, risk_loading_rate, expense_ratio, status,
                model_version, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            values,
        )
    return get_policy(policy_id)  # type: ignore[return-value]


def get_policy(policy_id: str) -> dict[str, object] | None:
    with closing(connect()) as connection:
        row = connection.execute(
            "SELECT * FROM policies WHERE policy_id = ?", (policy_id,)
        ).fetchone()
    return dict(row) if row else None


def list_policies() -> list[dict[str, object]]:
    with closing(connect()) as connection:
        rows = connection.execute(
            "SELECT * FROM policies ORDER BY created_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def expire_policies(as_of: date) -> int:
    """Mark contracts whose inclusive coverage window has ended as EXPIRED."""
    with closing(connect()) as connection:
        return connection.execute(
            "UPDATE policies SET status='EXPIRED', updated_at=? WHERE status='ACTIVE' AND window_end < ?",
            (_now(), as_of.isoformat()),
        ).rowcount


def start_monitoring_run(run_id: str, *, started_at: str, dry_run: bool, district: str | None) -> None:
    with closing(connect()) as connection:
        connection.execute(
            "INSERT INTO monitoring_runs (run_id, started_at, status, dry_run, district_filter) VALUES (?, ?, 'RUNNING', ?, ?)",
            (run_id, started_at, int(dry_run), district),
        )


def record_monitoring_result(result: dict[str, object]) -> None:
    with closing(connect()) as connection:
        connection.execute(
            """INSERT INTO monitoring_results (
                run_id, policy_id, district, observation_date, tmin, threshold_c,
                consecutive_nights, trigger_status, weather_source, data_type,
                settlement_status, retrieved_at, provenance_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, policy_id, observation_date) DO UPDATE SET
                tmin=excluded.tmin, trigger_status=excluded.trigger_status,
                settlement_status=excluded.settlement_status, retrieved_at=excluded.retrieved_at,
                provenance_json=excluded.provenance_json""",
            (result["run_id"], result["policy_id"], result["district"], result["observation_date"],
             float(result["tmin_c"]), float(result["threshold_c"]), int(result["consecutive_nights"]),
             result["trigger_status"], result["weather_source"], result["data_type"],
             result["settlement_status"], result["retrieved_at"],
             json.dumps(result.get("provenance", {}), ensure_ascii=False, sort_keys=True)),
        )


def finish_monitoring_run(
    run_id: str, *, completed_at: str, status: str, errors: list[str]
) -> None:
    with closing(connect()) as connection:
        connection.execute(
            "UPDATE monitoring_runs SET completed_at=?, status=?, error_summary=? WHERE run_id=?",
            (completed_at, status, json.dumps(errors, ensure_ascii=False), run_id),
        )


def recent_monitoring_results(limit: int = 200) -> list[dict[str, object]]:
    if limit < 1:
        raise ValueError("limit must be positive")
    with closing(connect()) as connection:
        rows = connection.execute(
            """SELECT r.*, m.started_at, m.dry_run, m.status AS cycle_status
               FROM monitoring_results r JOIN monitoring_runs m USING (run_id)
               ORDER BY m.started_at DESC, r.observation_date DESC, r.policy_id
               LIMIT ?""", (int(limit),),
        ).fetchall()
    results: list[dict[str, object]] = []
    for row in rows:
        item = dict(row)
        try:
            item["provenance"] = json.loads(str(item.pop("provenance_json")))
        except (TypeError, json.JSONDecodeError):
            item["provenance"] = {}
        results.append(item)
    return results


def latest_monitoring_run() -> dict[str, object] | None:
    with closing(connect()) as connection:
        row = connection.execute(
            "SELECT * FROM monitoring_runs ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    try:
        result["errors"] = json.loads(str(result.pop("error_summary"))) if result.get("error_summary") else []
    except json.JSONDecodeError:
        result["errors"] = []
    return result


def latest_successful_monitoring_run() -> dict[str, object] | None:
    with closing(connect()) as connection:
        row = connection.execute(
            "SELECT * FROM monitoring_runs WHERE status='SUCCEEDED' ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
    return dict(row) if row else None


def ledger(policy_id: str) -> list[dict[str, object]]:
    with closing(connect()) as connection:
        rows = connection.execute(
            """SELECT event_date, event_type, tmin, source, amount,
                      trigger_date, created_at
               FROM payout_events WHERE policy_id = ?
               ORDER BY event_date, event_type""",
            (policy_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def policy_observations(policy_id: str, source: str) -> list[dict[str, object]]:
    """Return persisted observations from one provider for trigger continuation."""
    with closing(connect()) as connection:
        rows = connection.execute(
            """SELECT event_date, tmin, source, data_type, retrieved_at, provenance_json
               FROM payout_events WHERE policy_id=? AND event_type='OBS' AND source=?
               ORDER BY event_date""", (policy_id, source),
        ).fetchall()
    values: list[dict[str, object]] = []
    for row in rows:
        item = dict(row)
        item["provenance"] = json.loads(str(item.pop("provenance_json") or "{}"))
        values.append(item)
    return values


def record_observation(
    policy_id: str,
    observation_date: str,
    tmin: float,
    source: str,
    *,
    data_type: str | None = None,
    retrieved_at: str | None = None,
    provenance: dict[str, object] | None = None,
) -> None:
    """Idempotently record or update an observation from one source."""
    if not source or len(source) > 100:
        raise ValueError("source must be a non-empty identifier of at most 100 characters")
    observed_day = date.fromisoformat(observation_date)
    if not math.isfinite(float(tmin)) or not float("-80") <= float(tmin) <= float("70"):
        raise ValueError("temperature is outside the supported Celsius range")
    observation_type = data_type or {
        "open-meteo": "historical_reanalysis",
        "open-meteo-archive": "historical_reanalysis",
        "manual": "manual_observation",
        "simulated": "simulated_observation",
    }.get(source, "weather_observation")
    if observation_type not in {"historical_reanalysis", "forecast", "verified_observation", "manual_observation", "simulated_observation", "weather_observation"}:
        raise ValueError("unsupported observation data_type")
    retrieval_timestamp = retrieved_at or _now()
    parsed_retrieval = datetime.fromisoformat(retrieval_timestamp.replace("Z", "+00:00"))
    if parsed_retrieval.tzinfo is None:
        raise ValueError("retrieved_at must include a timezone")
    provenance_json = json.dumps(provenance or {}, ensure_ascii=False, sort_keys=True)
    connection = connect()
    try:
        connection.execute("BEGIN IMMEDIATE")
        policy = connection.execute(
            "SELECT status, window_start, window_end FROM policies WHERE policy_id = ?",
            (policy_id,),
        ).fetchone()
        if not policy:
            raise ValueError(f"Unknown policy {policy_id!r}")
        if policy["status"] != "ACTIVE":
            raise ValueError("observations can only be recorded for an ACTIVE policy")
        if not date.fromisoformat(str(policy["window_start"])) <= observed_day <= date.fromisoformat(str(policy["window_end"])):
            raise ValueError("observation date must be inside the policy window")
        connection.execute(
            """INSERT INTO payout_events
                 (policy_id, event_date, event_type, tmin, source, created_at, data_type,
                  retrieved_at, provenance_json)
               VALUES (?, ?, 'OBS', ?, ?, ?, ?, ?, ?)
               ON CONFLICT(policy_id, event_date, event_type, source)
               DO UPDATE SET tmin = excluded.tmin, created_at = excluded.created_at,
                 data_type = excluded.data_type, retrieved_at = excluded.retrieved_at,
                 provenance_json = excluded.provenance_json""",
            (policy_id, observation_date, float(tmin), source, _now(), observation_type,
             retrieval_timestamp, provenance_json),
        )
        connection.execute("COMMIT")
    except Exception:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


def _evaluate_rows(policy: dict[str, object], rows: list[sqlite3.Row]) -> dict[str, object]:
    """Build a readable trigger trace; simulated values override same-day live values."""
    observed_by_date: dict[str, tuple[float, str]] = {}
    for row in rows:
        observed_by_date.setdefault(str(row["event_date"]), (float(row["tmin"]), str(row["source"])))

    first = date.fromisoformat(str(policy["window_start"]))
    last = date.fromisoformat(str(policy["window_end"]))
    threshold = float(policy["threshold_c"])
    required = int(policy["consecutive_nights"])
    day = first
    run = max_run = cold_nights = observed_days = 0
    trigger_date: str | None = None
    daily: list[dict[str, object]] = []
    while day <= last:
        record = observed_by_date.get(day.isoformat())
        temperature = record[0] if record else None
        source = record[1] if record else None
        is_cold = temperature is not None and temperature < threshold
        if temperature is None:
            run = 0
        else:
            observed_days += 1
            cold_nights += int(is_cold)
            run = run + 1 if is_cold else 0
        max_run = max(max_run, run)
        if run >= required and trigger_date is None:
            trigger_date = day.isoformat()
        daily.append({
            "date": day.isoformat(),
            "tmin_c": temperature,
            "source": source,
            "below_threshold": is_cold if temperature is not None else None,
            "consecutive_cold_nights": run,
        })
        day += timedelta(days=1)
    total_days = (last - first).days + 1
    return {
        "triggered": trigger_date is not None,
        "trigger_date": trigger_date,
        "required_consecutive_nights": required,
        "observed_days": observed_days,
        "missing_days": total_days - observed_days,
        "cold_nights": cold_nights,
        "longest_cold_run": max_run,
        "daily": daily,
    }


def evaluate_observations(policy: dict[str, object], observations: list[dict[str, object]]) -> dict[str, object]:
    """Evaluate supplied observations with the same deterministic streak engine."""
    rows = [
        {"event_date": item["date"], "tmin": item["tmin_c"], "source": item.get("source", "weather")}
        for item in observations
    ]
    return {"policy_id": str(policy["policy_id"]), **_evaluate_rows(policy, rows)}


def evaluate_policy(policy_id: str, allowed_sources: set[str] | None = None) -> dict[str, object]:
    """Explain the current trigger state and show every in-window observation."""
    policy = get_policy(policy_id)
    if policy is None:
        raise ValueError(f"Unknown policy {policy_id!r}")
    with closing(connect()) as connection:
        source_sql = ""
        source_args: list[object] = []
        if allowed_sources is not None:
            if not allowed_sources:
                return {"policy_id": policy_id, "status": policy["status"], **_evaluate_rows(policy, [])}
            source_sql = f" AND source IN ({','.join('?' for _ in allowed_sources)})"
            source_args = sorted(allowed_sources)
        rows = connection.execute(
            """SELECT event_date, tmin, source FROM payout_events
               WHERE policy_id = ? AND event_type = 'OBS'
                 AND event_date BETWEEN ? AND ?"""
            + source_sql +
            """ ORDER BY event_date,
                 CASE WHEN source='simulated' THEN 0
                      WHEN source IN ('open-meteo','open-meteo-archive') THEN 1 ELSE 2 END""",
            (policy_id, policy["window_start"], policy["window_end"], *source_args),
        ).fetchall()
    return {"policy_id": policy_id, "status": policy["status"], **_evaluate_rows(policy, rows)}


def settle_policy(
    policy_id: str,
    *,
    allowed_sources: set[str] | None = None,
    payout_source: str = "oracle",
    require_verified_observations: bool = False,
) -> dict[str, object]:
    """Settle an ACTIVE policy when its consecutive-night trigger is met.

    Manual and simulated observations are the local demo's default permitted
    settlement sources. Automated callers must pass an explicit allow-list.
    The status transition and payout ledger write share one transaction.
    """
    connection = connect()
    try:
        connection.execute("BEGIN IMMEDIATE")
        policy_row = connection.execute(
            "SELECT * FROM policies WHERE policy_id = ?", (policy_id,)
        ).fetchone()
        if not policy_row:
            raise ValueError(f"Unknown policy {policy_id!r}")
        policy = dict(policy_row)
        if policy["status"] != "ACTIVE":
            connection.execute("COMMIT")
            return {"policy_id": policy_id, "status": policy["status"], "paid": False}

        settlement_sources = {"manual", "simulated"} if allowed_sources is None else set(allowed_sources)
        if not settlement_sources:
            connection.execute("COMMIT")
            return {"policy_id": policy_id, "status": "ACTIVE", "paid": False, "triggered": False}
        source_sql = f" AND source IN ({','.join('?' for _ in settlement_sources)})"
        source_args: list[object] = sorted(settlement_sources)
        if require_verified_observations:
            source_sql += " AND data_type = 'verified_observation'"
        rows = connection.execute(
            """SELECT event_date, tmin, source FROM payout_events
               WHERE policy_id = ? AND event_type = 'OBS'
                 AND event_date BETWEEN ? AND ?"""
            + source_sql +
            """ ORDER BY event_date,
                 CASE WHEN source='simulated' THEN 0
                      WHEN source IN ('open-meteo','open-meteo-archive') THEN 1 ELSE 2 END""",
            (policy_id, policy["window_start"], policy["window_end"], *source_args),
        ).fetchall()
        evaluation = _evaluate_rows(policy, rows)
        trigger_date = evaluation["trigger_date"]
        if not evaluation["triggered"]:
            connection.execute("COMMIT")
            return {"policy_id": policy_id, "status": "ACTIVE", "paid": False, **evaluation}

        timestamp = _now()
        updated = connection.execute(
            """UPDATE policies SET status = 'PAID', updated_at = ?
               WHERE policy_id = ? AND status = 'ACTIVE'""",
            (timestamp, policy_id),
        ).rowcount
        if updated == 1:
            connection.execute(
                """INSERT INTO payout_events
                     (policy_id, event_date, event_type, source, amount,
                      trigger_date, created_at)
                   VALUES (?, ?, 'PAYOUT', ?, ?, ?, ?)
                   ON CONFLICT(policy_id, event_date, event_type, source) DO NOTHING""",
                (policy_id, trigger_date, payout_source, float(policy["sum_insured"]), trigger_date, timestamp),
            )
        connection.execute("COMMIT")
        return {
            "policy_id": policy_id,
            "status": "PAID" if updated == 1 else "ACTIVE",
            "paid": updated == 1,
            "amount": float(policy["sum_insured"]) if updated == 1 else 0.0,
            "trigger_date": trigger_date,
            **evaluation,
        }
    except Exception:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


def simulate_cold_wave(policy_id: str, delta_c: float = 1.4) -> dict[str, object]:
    """Inject the contract's required cold nights and run the local oracle."""
    policy = get_policy(policy_id)
    if policy is None:
        raise ValueError(f"Unknown policy {policy_id!r}")
    if policy["status"] != "ACTIVE":
        return {"policy_id": policy_id, "status": policy["status"], "paid": False}
    if delta_c <= 0:
        raise ValueError("delta_c must be positive")

    first = date.fromisoformat(str(policy["window_start"]))
    for offset in range(int(policy["consecutive_nights"])):
        observation_date = (first + timedelta(days=offset)).isoformat()
        record_observation(
            policy_id,
            observation_date,
            float(policy["threshold_c"]) - float(delta_c),
            source="simulated",
        )
    return settle_policy(policy_id)

