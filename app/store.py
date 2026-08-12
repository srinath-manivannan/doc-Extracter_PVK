from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse


MYSQL_IDENT_RE = re.compile(r"^[A-Za-z0-9_]+$")


class BillStore:
    def __init__(self, data_dir: str) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.data_dir / "bills.json"
        self.lock = threading.Lock()
        self.db = None

        if os.getenv("DB_DRIVER", "").lower() == "mysql" or os.getenv("MYSQL_DSN"):
            self.db = self._connect_mysql()
            self._ensure_mysql_schema()

    def list(self) -> list[dict[str, Any]]:
        if self.db is not None:
            return self._list_mysql()
        with self.lock:
            bills = self._load()
        return sorted(bills, key=lambda b: b.get("created_at", ""), reverse=True)

    def add(self, bill: dict[str, Any]) -> None:
        bill.setdefault("id", str(uuid.uuid4()))
        bill.setdefault("created_at", _now_iso())
        bill.setdefault("fields", {})
        if self.db is not None:
            self._add_mysql(bill)
            return
        with self.lock:
            bills = self._load()
            bills.append(bill)
            self._save(bills)

    def delete(self, bill_id: str) -> bool:
        if self.db is not None:
            return self._delete_mysql(bill_id)
        with self.lock:
            bills = self._load()
            kept = [b for b in bills if b.get("id") != bill_id]
            if len(kept) == len(bills):
                return False
            self._save(kept)
            return True

    def _load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def _save(self, bills: list[dict[str, Any]]) -> None:
        tmp = self.path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(bills, fh, ensure_ascii=False, indent=2)
        tmp.replace(self.path)

    def _connect_mysql(self):
        import mysql.connector

        dsn = os.getenv("MYSQL_DSN")
        if dsn:
            base_config, database = _parse_mysql_dsn(dsn)
        else:
            database = _env("MYSQL_DATABASE", "docextract")
            base_config = {
                "host": _env("MYSQL_HOST", "localhost"),
                "port": int(_env("MYSQL_PORT", "3306")),
                "user": _env("MYSQL_USER", "root"),
                "password": os.getenv("MYSQL_PASSWORD", ""),
                "charset": "utf8mb4",
                "use_unicode": True,
            }
        if not MYSQL_IDENT_RE.match(database):
            raise RuntimeError(f"invalid mysql database name {database!r}")

        server = mysql.connector.connect(**base_config)
        cursor = server.cursor()
        cursor.execute(
            f"CREATE DATABASE IF NOT EXISTS `{database}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
        )
        cursor.close()
        server.close()
        return mysql.connector.connect(**base_config, database=database)

    def _ensure_mysql_schema(self) -> None:
        cursor = self.db.cursor()
        cursor.execute(
            """
CREATE TABLE IF NOT EXISTS bills (
  id VARCHAR(36) PRIMARY KEY,
  created_at DATETIME(6) NOT NULL,
  file_name VARCHAR(512) NOT NULL,
  page INT NOT NULL DEFAULT 0,
  purpose VARCHAR(512) NOT NULL,
  doc_type VARCHAR(128) NOT NULL,
  title VARCHAR(512) NOT NULL,
  bill_no VARCHAR(128) NOT NULL,
  bill_date VARCHAR(32) NOT NULL,
  amount DECIMAL(12,2) NOT NULL DEFAULT 0,
  fields JSON NULL,
  INDEX idx_bills_created_at (created_at),
  INDEX idx_bills_page (page),
  INDEX idx_bills_bill_no (bill_no)
) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci
"""
        )
        self.db.commit()
        cursor.close()

    def _list_mysql(self) -> list[dict[str, Any]]:
        cursor = self.db.cursor(dictionary=True)
        cursor.execute(
            """
SELECT id, created_at, file_name, page, purpose, doc_type, title, bill_no, bill_date, amount, fields
FROM bills
ORDER BY created_at DESC
"""
        )
        bills = []
        for row in cursor.fetchall():
            created = row["created_at"]
            if isinstance(created, datetime):
                created_at = created.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")
            else:
                created_at = str(created)
            bills.append(
                {
                    "id": row["id"],
                    "created_at": created_at,
                    "file_name": row["file_name"],
                    "page": row["page"],
                    "purpose": row["purpose"],
                    "doc_type": row["doc_type"],
                    "title": row["title"],
                    "bill_no": row["bill_no"],
                    "date": row["bill_date"],
                    "amount": float(row["amount"] or 0),
                    "fields": json.loads(row["fields"] or "{}"),
                }
            )
        cursor.close()
        return bills

    def _add_mysql(self, bill: dict[str, Any]) -> None:
        cursor = self.db.cursor()
        cursor.execute(
            """
INSERT INTO bills (id, created_at, file_name, page, purpose, doc_type, title, bill_no, bill_date, amount, fields)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
""",
            (
                bill["id"],
                _parse_time(bill["created_at"]),
                bill.get("file_name", ""),
                int(bill.get("page") or 0),
                bill.get("purpose", ""),
                bill.get("doc_type", ""),
                bill.get("title", ""),
                bill.get("bill_no", ""),
                bill.get("date", ""),
                float(bill.get("amount") or 0),
                json.dumps(bill.get("fields") or {}, ensure_ascii=False),
            ),
        )
        self.db.commit()
        cursor.close()

    def _delete_mysql(self, bill_id: str) -> bool:
        cursor = self.db.cursor()
        cursor.execute("DELETE FROM bills WHERE id = %s", (bill_id,))
        self.db.commit()
        deleted = cursor.rowcount > 0
        cursor.close()
        return deleted


def bill_from_fields(file_name: str, purpose: str, page: int, fields: dict[str, Any] | None) -> dict[str, Any]:
    fields = fields or {}
    title = _str_field(fields, "title")
    return {
        "id": str(uuid.uuid4()),
        "created_at": _now_iso(),
        "file_name": file_name,
        "page": page,
        "purpose": purpose.strip() or title,
        "doc_type": _str_field(fields, "doc_type"),
        "title": title,
        "bill_no": _str_field(fields, "bill_no"),
        "date": _str_field(fields, "date"),
        "amount": _num_field(fields, "amount"),
        "fields": fields,
    }


def _str_field(fields: dict[str, Any], key: str) -> str:
    value = fields.get(key)
    return value.strip() if isinstance(value, str) else ""


def _num_field(fields: dict[str, Any], key: str) -> float:
    value = fields.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip().replace(",", ""))
        except ValueError:
            return 0.0
    return 0.0


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_time(value: str) -> datetime:
    clean = value.replace("Z", "+00:00")
    return datetime.fromisoformat(clean).astimezone(timezone.utc).replace(tzinfo=None)


def _env(key: str, default: str) -> str:
    value = os.getenv(key, "").strip()
    return value or default


def _parse_mysql_dsn(dsn: str) -> tuple[dict[str, Any], str]:
    if dsn.startswith("mysql://"):
        parsed = urlparse(dsn)
        database = parsed.path.lstrip("/")
        return (
            {
                "host": parsed.hostname or "localhost",
                "port": parsed.port or 3306,
                "user": unquote(parsed.username or "root"),
                "password": unquote(parsed.password or ""),
                "charset": "utf8mb4",
                "use_unicode": True,
            },
            database,
        )

    # Legacy DSN: user:pass@tcp(host:port)/database?parseTime=true
    match = re.match(
        r"(?P<user>[^:@/]+)(?::(?P<password>[^@]*))?@(?:tcp\((?P<hostport>[^)]*)\)|[^/]*)/(?P<database>[^?]+)",
        dsn,
    )
    if not match:
        raise RuntimeError("invalid MYSQL_DSN")
    hostport = match.group("hostport") or "localhost:3306"
    if ":" in hostport:
        host, port = hostport.rsplit(":", 1)
    else:
        host, port = hostport, "3306"
    return (
        {
            "host": host or "localhost",
            "port": int(port or "3306"),
            "user": match.group("user") or "root",
            "password": match.group("password") or "",
            "charset": "utf8mb4",
            "use_unicode": True,
        },
        match.group("database"),
    )
