import base64
import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone

import jwt


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    hashed = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return base64.b64encode(salt + hashed).decode()


def verify_password(password: str, encoded: str) -> bool:
    try:
        raw = base64.b64decode(encoded, validate=True)
        actual = hashlib.scrypt(password.encode(), salt=raw[:16], n=2**14, r=8, p=1)
        return hmac.compare_digest(actual, raw[16:])
    except (ValueError, TypeError):
        return False


def issue_token(user, secret):
    now = datetime.now(timezone.utc)
    return jwt.encode({"sub": str(user["id"]), "tenant": str(user["tenant_id"]), "iat": now,
                       "exp": now + timedelta(hours=2), "iss": "rag-service", "aud": "rag-api"}, secret, algorithm="HS256")


def decode_token(token, secret):
    return jwt.decode(token, secret, algorithms=["HS256"], audience="rag-api", issuer="rag-service", options={"require": ["sub", "tenant", "exp", "iat"]})
