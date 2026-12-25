"""Run with python -m monitor from the repository root."""

import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path

from .engine import InputError, database, ingest, list_alerts, load_rules, review, review_history


def positive_int(value):
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a positive integer") from error
    if not 1 <= parsed <= 2**63 - 1:
        raise argparse.ArgumentTypeError("expected a positive integer in range")
    return parsed


def main():
    parser = argparse.ArgumentParser(description="Local AML transaction monitoring pilot")
    parser.add_argument("--db", required=True, type=Path, help="path to the local SQLite database")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest_cmd = commands.add_parser("ingest", help="validate and process a chronological CSV")
    ingest_cmd.add_argument("csv", type=Path)
    ingest_cmd.add_argument("--rules", type=Path, required=True, help="JSON rule configuration")
    alerts_cmd = commands.add_parser("alerts", help="list alerts as JSON lines")
    alerts_cmd.add_argument("--status", choices=("open", "closed", "escalated"), default="open")
    alerts_cmd.add_argument("--limit", type=positive_int, default=100)
    review_cmd = commands.add_parser("review", help="close or escalate an open alert")
    review_cmd.add_argument("alert_id", type=positive_int)
    review_cmd.add_argument("--status", choices=("closed", "escalated"), required=True)
    review_cmd.add_argument("--actor", required=True)
    review_cmd.add_argument("--note", required=True)
    history_cmd = commands.add_parser("history", help="list review events for an alert")
    history_cmd.add_argument("alert_id", type=positive_int)
    args = parser.parse_args()

    try:
        rules = load_rules(args.rules) if args.command == "ingest" else None
        with database(args.db) as conn:
            if args.command == "ingest":
                print(json.dumps(ingest(conn, args.csv, rules)))
            elif args.command == "alerts":
                for alert in list_alerts(conn, args.status, args.limit):
                    print(json.dumps(alert))
            elif args.command == "review":
                print(json.dumps(review(conn, args.alert_id, args.status, args.actor, args.note)))
            elif args.command == "history":
                for event in review_history(conn, args.alert_id):
                    print(json.dumps(event))
    except (InputError, OSError, csv.Error, ValueError, sqlite3.Error) as error:
        parser.exit(2, f"monitor: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
