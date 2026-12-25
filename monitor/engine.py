"""Validate a transaction feed, evaluate rules, and record review decisions."""

import csv
import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import ENGINE_VERSION

FIELDS = ("transaction_id", "occurred_at", "sender_id", "receiver_id",
          "amount_minor", "currency")
NETWORK_RULES = {
    "fan_in": ("receiver_id", "sender_id"),
    "fan_out": ("sender_id", "receiver_id"),
}
SCHEMA_VERSION = 1
APPLICATION_ID = 0x414D4C31
MAX_SQLITE_INTEGER = 2**63 - 1


class InputError(ValueError):
    """The supplied feed, configuration, or review is invalid."""


def utc_string(value):
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds")


def now():
    return utc_string(datetime.now(timezone.utc))


def integer_in_range(value, upper):
    return type(value) is int and 0 < value <= upper


def currency_code(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Z]{3}", value) is not None


def load_rules(path):
    def unique_keys(pairs):
        values = {}
        for key, value in pairs:
            if key in values:
                raise InputError("duplicate key in rule configuration")
            values[key] = value
        return values

    with path.open(encoding="utf-8") as stream:
        rules = json.load(stream, object_pairs_hook=unique_keys)
    if not isinstance(rules, dict) or not rules or rules.keys() - {"large_payment", *NETWORK_RULES}:
        raise InputError("configure at least one supported rule: large_payment, fan_in, fan_out")
    if "large_payment" in rules:
        limits = rules["large_payment"]
        if not isinstance(limits, dict) or not limits or not all(
            currency_code(code) and integer_in_range(limit, MAX_SQLITE_INTEGER)
            for code, limit in limits.items()
        ):
            raise InputError("large_payment needs currency codes mapped to positive minor-unit thresholds")
    for name in NETWORK_RULES.keys() & rules.keys():
        settings = rules[name]
        if not isinstance(settings, dict) or settings.keys() != {"lookback_hours", "min_counterparties"}:
            raise InputError(f"{name} requires lookback_hours and min_counterparties")
        if not integer_in_range(settings["lookback_hours"], 8760) or not integer_in_range(
            settings["min_counterparties"], MAX_SQLITE_INTEGER
        ):
            raise InputError(f"{name} needs a lookback of 1–8760 hours and a positive counterparty threshold")
    return rules


@contextmanager
def database(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Create the database with owner-only permissions where the OS supports POSIX permissions.
    try:
        path.touch(mode=0o600, exist_ok=False)
    except FileExistsError:
        pass
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("BEGIN IMMEDIATE")
        try:
            app_id = conn.execute("PRAGMA application_id").fetchone()[0]
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if (app_id, version) == (0, 0) and not conn.execute(
                "SELECT 1 FROM sqlite_schema LIMIT 1"
            ).fetchone():
                schema = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
                for statement in schema.split(";"):
                    if statement.strip():
                        conn.execute(statement)
                conn.execute(f"PRAGMA application_id = {APPLICATION_ID}")
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            elif (app_id, version) != (APPLICATION_ID, SCHEMA_VERSION):
                raise InputError("unsupported monitoring database or schema version")
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        yield conn
    finally:
        conn.close()


def parse_transaction(row, line):
    if None in row or any(row[field] is None for field in FIELDS):
        raise InputError(f"line {line}: CSV row has the wrong number of fields")
    transaction_id, timestamp, sender_id, receiver_id, minor_units, currency = (
        row[field].strip() for field in FIELDS
    )
    if not all(re.fullmatch(r"[!-~]{1,128}", value) for value in (transaction_id, sender_id, receiver_id)):
        raise InputError(f"line {line}: identifiers must be 1–128 printable ASCII characters without spaces")
    if not re.fullmatch(r"[0-9]{1,19}", minor_units) or not integer_in_range(
        int(minor_units), MAX_SQLITE_INTEGER
    ):
        raise InputError(f"line {line}: amount_minor must be a positive integer in range")
    if not currency_code(currency):
        raise InputError(f"line {line}: currency must be a three-letter uppercase code")
    if not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
        r"(?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])", timestamp
    ):
        raise InputError(f"line {line}: occurred_at requires ISO 8601 date, time and UTC offset")
    try:
        occurred = datetime.fromisoformat(timestamp).astimezone(timezone.utc)
        if occurred.year < 2:
            raise ValueError("year too early for rule lookback")
    except (ValueError, OverflowError) as error:
        raise InputError(f"line {line}: invalid occurred_at") from error
    return (transaction_id, utc_string(occurred), sender_id, receiver_id, int(minor_units), currency)


def evaluate(conn, transaction, rules):
    _, occurred_at, sender_id, receiver_id, amount, currency = transaction
    limit = rules.get("large_payment", {}).get(currency)
    if limit is not None and amount >= limit:
        yield "large_payment", {"currency": currency, "observed_minor": amount, "threshold_minor": limit}
    for name, (account_column, counterparty_column) in NETWORK_RULES.items():
        if name not in rules:
            continue
        settings = rules[name]
        occurred = datetime.fromisoformat(occurred_at)
        start = utc_string(occurred - timedelta(hours=settings["lookback_hours"]))
        account_id = receiver_id if name == "fan_in" else sender_id
        count = conn.execute(
            f"SELECT COUNT(DISTINCT {counterparty_column}) FROM transactions "
            f"WHERE {account_column} = ? AND occurred_at >= ? AND occurred_at < ?",
            (account_id, start, occurred_at),
        ).fetchone()[0]
        threshold = settings["min_counterparties"]
        if count >= threshold:
            yield name, {
                "prior_distinct_counterparties": count,
                "min_counterparties": threshold,
                "window_start_inclusive": start,
                "window_end_exclusive": occurred_at,
            }


def ingest(conn, path, rules):
    counts = {"accepted": 0, "replayed": 0, "alerts": 0}
    with path.open(encoding="utf-8-sig", newline="") as stream, conn:
        reader = csv.DictReader(stream, strict=True)
        headers = reader.fieldnames
        if headers is None or len(headers) != len(FIELDS) or set(headers) != set(FIELDS):
            raise InputError("CSV requires these columns: " + ", ".join(FIELDS))
        conn.execute("BEGIN IMMEDIATE")
        watermark = conn.execute("SELECT MAX(occurred_at) FROM transactions").fetchone()[0]
        run_id = conn.execute(
            "INSERT INTO ingest_runs (started_at, engine_version, rules_json) VALUES (?, ?, ?)",
            (now(), ENGINE_VERSION, json.dumps(rules, sort_keys=True)),
        ).lastrowid
        for row in reader:
            transaction = parse_transaction(row, reader.line_num)
            transaction_id, occurred_at, *_ = transaction
            existing = conn.execute(
                "SELECT transaction_id, occurred_at, sender_id, receiver_id, amount_minor, currency "
                "FROM transactions WHERE transaction_id = ?", (transaction_id,)
            ).fetchone()
            if existing is not None:
                if tuple(existing) != transaction:
                    raise InputError(f"line {reader.line_num}: transaction ID conflicts with stored data")
                counts["replayed"] += 1
                continue
            if watermark is not None and occurred_at < watermark:
                raise InputError(f"line {reader.line_num}: new transaction predates the stored feed watermark")
            conn.execute(
                "INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?)", transaction
            )
            for rule, evidence in evaluate(conn, transaction, rules):
                conn.execute(
                    "INSERT INTO alerts (transaction_id, run_id, rule, evidence_json) VALUES (?, ?, ?, ?)",
                    (transaction_id, run_id, rule, json.dumps(evidence, sort_keys=True)),
                )
                counts["alerts"] += 1
            watermark = occurred_at
            counts["accepted"] += 1
    return {"run_id": run_id, **counts}


def list_alerts(conn, status, limit):
    rows = conn.execute(
        "SELECT a.id AS alert_id, a.transaction_id, t.occurred_at, a.rule, a.status, "
        "a.evidence_json, a.run_id, r.engine_version, r.rules_json "
        "FROM alerts a JOIN transactions t ON t.transaction_id = a.transaction_id "
        "JOIN ingest_runs r ON r.id = a.run_id WHERE a.status = ? ORDER BY a.id LIMIT ?",
        (status, limit),
    )
    for row in rows:
        alert = dict(row)
        alert["evidence"] = json.loads(alert.pop("evidence_json"))
        alert["rule_config"] = json.loads(alert.pop("rules_json"))[alert["rule"]]
        yield alert


def review(conn, alert_id, status, actor, note):
    if status not in {"closed", "escalated"}:
        raise InputError("review status must be closed or escalated")
    actor, note = actor.strip(), note.strip()
    if not 1 <= len(actor) <= 128 or not 1 <= len(note) <= 2000:
        raise InputError("actor and note are required (up to 128 and 2,000 characters respectively)")
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        changed = conn.execute(
            "UPDATE alerts SET status = ? WHERE id = ? AND status = 'open'", (status, alert_id)
        )
        if changed.rowcount != 1:
            raise InputError("alert does not exist or has already been reviewed")
        reviewed_at = now()
        conn.execute(
            "INSERT INTO review_events (alert_id, reviewed_at, actor, previous_status, status, note) "
            "VALUES (?, ?, ?, 'open', ?, ?)",
            (alert_id, reviewed_at, actor, status, note),
        )
    return {"alert_id": alert_id, "status": status, "reviewed_at": reviewed_at}


def review_history(conn, alert_id):
    if not conn.execute("SELECT 1 FROM alerts WHERE id = ?", (alert_id,)).fetchone():
        raise InputError("alert does not exist")
    for row in conn.execute(
        "SELECT alert_id, reviewed_at, actor, previous_status, status, note "
        "FROM review_events WHERE alert_id = ? ORDER BY id", (alert_id,)
    ):
        yield dict(row)
