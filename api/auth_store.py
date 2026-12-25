"""
api/auth_store.py
-----------------------------------------------------------------
SQLite-backed User Registration & Login Store for QuantumMed AI.
Uses PBKDF2-HMAC-SHA256 password hashing and HMAC-SHA256 session tokens.
-----------------------------------------------------------------
"""

import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from datetime import datetime


TOKEN_SECRET = os.environ.get("QUANTUMMED_SECRET", "quantummed-ai-5th-sem-ieee-secret-key").encode("utf-8")


class AuthStore:
    """Manages persistent user registration, login verification, and signed session tokens."""

    def __init__(self, db_path: str = "results/users.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    role TEXT NOT NULL,
                    password_salt TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def _hash_password(password: str, salt_hex: str = None) -> tuple:
        if salt_hex is None:
            salt_hex = secrets.token_hex(16)
        dk = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            120_000,
        )
        return salt_hex, dk.hex()

    @staticmethod
    def _create_token(user_id: int, email: str, role: str, full_name: str) -> str:
        payload = {
            "uid": user_id,
            "email": email,
            "role": role,
            "name": full_name,
            "exp": int(time.time()) + 86400 * 7,
        }
        payload_b64 = base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).decode("utf-8")
        sig = hmac.new(TOKEN_SECRET, payload_b64.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{payload_b64}.{sig}"

    @staticmethod
    def verify_token(token: str) -> dict:
        if not token or "." not in token:
            raise ValueError("Invalid token format")
        payload_b64, sig = token.rsplit(".", 1)
        expected_sig = hmac.new(TOKEN_SECRET, payload_b64.encode("utf-8"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            raise ValueError("Invalid token signature")
        payload = json.loads(base64.urlsafe_b64decode(payload_b64.encode("utf-8")).decode("utf-8"))
        if payload.get("exp", 0) < time.time():
            raise ValueError("Token expired")
        return payload

    def register_user(self, full_name: str, email: str, password: str, role: str = "Pharmacist") -> dict:
        clean_email = email.strip().lower()
        clean_name = full_name.strip()
        clean_role = role.strip() or "Pharmacist"

        if len(clean_name) < 2:
            raise ValueError("Full name must be at least 2 characters.")
        if "@" not in clean_email or "." not in clean_email:
            raise ValueError("Please enter a valid email address.")
        if len(password) < 6:
            raise ValueError("Password must be at least 6 characters.")

        salt_hex, pw_hash = self._hash_password(password)
        created_at = datetime.now().isoformat()

        try:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO users (full_name, email, role, password_salt, password_hash, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (clean_name, clean_email, clean_role, salt_hex, pw_hash, created_at),
                )
                conn.commit()
                user_id = cur.lastrowid
        except sqlite3.IntegrityError:
            raise ValueError("An account with this email already exists.")

        token = self._create_token(user_id, clean_email, clean_role, clean_name)
        return {
            "token": token,
            "user": {
                "id": user_id,
                "full_name": clean_name,
                "email": clean_email,
                "role": clean_role,
                "created_at": created_at,
            },
        }

    def login_user(self, email: str, password: str) -> dict:
        clean_email = email.strip().lower()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, full_name, email, role, password_salt, password_hash, created_at FROM users WHERE email = ?",
                (clean_email,),
            ).fetchone()

        if row is None:
            raise ValueError("Invalid email or password.")

        _, computed_hash = self._hash_password(password, salt_hex=row["password_salt"])
        if not hmac.compare_digest(computed_hash, row["password_hash"]):
            raise ValueError("Invalid email or password.")

        token = self._create_token(row["id"], row["email"], row["role"], row["full_name"])
        return {
            "token": token,
            "user": {
                "id": row["id"],
                "full_name": row["full_name"],
                "email": row["email"],
                "role": row["role"],
                "created_at": row["created_at"],
            },
        }
