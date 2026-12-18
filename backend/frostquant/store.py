"""SQLite-backed policy store for the local-first demo."""

from __future__ import annotations

from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import os
from pathlib import Path
import sqlite3
import uuid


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
        CREATE INDEX IF NOT EXISTS idx_payout_events_policy
            ON payout_events(policy_id, event_date, event_type);
        """
    )
    policy_columns = {str(row["name"]) for row in connection.execute("PRAGMA table_info(policies)")}
    if "risk_loading_rate" not in policy_columns:
        connection.execute("ALTER TABLE policies ADD COLUMN risk_loading_rate REAL NOT NULL DEFAULT 0.15")
    if "expense_ratio" not in policy_columns:
        connection.execute("ALTER TABLE policies ADD COLUMN expense_ratio REAL NOT NULL DEFAULT 0.10")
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


def record_observation(
    policy_id: str,
    observation_date: str,
    tmin: float,
    source: str,
) -> None:
    """Idempotently record or update an observation from one source."""
    if source not in {"open-meteo", "manual", "simulated"}:
        raise ValueError("source must be 'open-meteo', 'manual', or 'simulated'")
    observed_day = date.fromisoformat(observation_date)
    if not float("-80") <= float(tmin) <= float("70"):
        raise ValueError("temperature is outside the supported Celsius range")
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
                 (policy_id, event_date, event_type, tmin, source, created_at)
               VALUES (?, ?, 'OBS', ?, ?, ?)
               ON CONFLICT(policy_id, event_date, event_type, source)
               DO UPDATE SET tmin = excluded.tmin, created_at = excluded.created_at""",
            (policy_id, observation_date, float(tmin), source, _now()),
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


def evaluate_policy(policy_id: str) -> dict[str, object]:
    """Explain the current trigger state and show every in-window observation."""
    policy = get_policy(policy_id)
    if policy is None:
        raise ValueError(f"Unknown policy {policy_id!r}")
    with closing(connect()) as connection:
        rows = connection.execute(
            """SELECT event_date, tmin, source FROM payout_events
               WHERE policy_id = ? AND event_type = 'OBS'
                 AND event_date BETWEEN ? AND ?
               ORDER BY event_date,
                 CASE source WHEN 'simulated' THEN 0 WHEN 'open-meteo' THEN 1 ELSE 2 END""",
            (policy_id, policy["window_start"], policy["window_end"]),
        ).fetchall()
    return {"policy_id": policy_id, "status": policy["status"], **_evaluate_rows(policy, rows)}


def settle_policy(policy_id: str) -> dict[str, object]:
    """Settle an ACTIVE policy when its consecutive-night trigger is met.

    Simulated observations override live-source observations for the same date
    in the demo. The status transition and payout ledger write share a single
    SQLite transaction, so a retry cannot create a second payout.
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

        rows = connection.execute(
            """SELECT event_date, tmin, source FROM payout_events
               WHERE policy_id = ? AND event_type = 'OBS'
                 AND event_date BETWEEN ? AND ?
               ORDER BY event_date,
                 CASE source WHEN 'simulated' THEN 0 WHEN 'open-meteo' THEN 1 ELSE 2 END""",
            (policy_id, policy["window_start"], policy["window_end"]),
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
                   VALUES (?, ?, 'PAYOUT', 'oracle', ?, ?, ?)
                   ON CONFLICT(policy_id, event_date, event_type, source) DO NOTHING""",
                (policy_id, trigger_date, float(policy["sum_insured"]), trigger_date, timestamp),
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

