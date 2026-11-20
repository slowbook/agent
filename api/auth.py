"""Email + password authentication with scrypt hashes and JWT access tokens."""

import base64
import hashlib
import hmac
import logging
import os
import re
import secrets
import time

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from api import db

logger = logging.getLogger("api.auth")

EMAIL = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,255}\.[A-Za-z]{2,}$")
MIN_PASSWORD = 8
TOKEN_DAYS = 7
ALGORITHM = "HS256"

# scrypt parameters: ~16 MB and tens of ms per hash (OWASP-recommended range).
SCRYPT_N, SCRYPT_R, SCRYPT_P = 2**14, 8, 1


def _secret() -> str:
    secret = (os.getenv("JWT_SECRET") or "").strip().strip("'\"")
    if not secret:
        # Dev fallback: tokens stop working when the server restarts.
        secret = os.environ["JWT_SECRET"] = secrets.token_urlsafe(48)
        logger.warning("JWT_SECRET not set; generated a temporary one.")
    return secret


# --- Passwords -------------------------------------------------------------
def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=32)
    b64 = lambda b: base64.b64encode(b).decode()
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${b64(salt)}${b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, digest = stored.split("$")
        expected = base64.b64decode(digest)
        actual = hashlib.scrypt(
            password.encode(), salt=base64.b64decode(salt),
            n=int(n), r=int(r), p=int(p), dklen=len(expected),
        )
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


# Constant-cost check for unknown emails, so response time doesn't reveal
# which emails are registered.
_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


# --- Tokens ----------------------------------------------------------------
def create_token(user_id: str) -> str:
    now = int(time.time())
    return jwt.encode(
        {"sub": user_id, "iat": now, "exp": now + TOKEN_DAYS * 86400},
        _secret(),
        algorithm=ALGORITHM,
    )


def _decode(token: str) -> str:
    try:
        payload = jwt.decode(token, _secret(), algorithms=[ALGORITHM], options={"require": ["sub", "exp"]})
    except jwt.ExpiredSignatureError:
        raise HTTPException(401, "Session expired. Please sign in again.")
    except jwt.InvalidTokenError:
        raise HTTPException(401, "Invalid session. Please sign in again.")
    return payload["sub"]


_bearer = HTTPBearer(auto_error=False)


def current_user(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> dict:
    """FastAPI dependency: the signed-in user, or 401."""
    if creds is None or creds.scheme.lower() != "bearer":
        raise HTTPException(401, "Please sign in.")
    user = db.get_user(_decode(creds.credentials))
    if not user:
        raise HTTPException(401, "Account not found. Please sign in again.")
    return user


# --- Sign up / sign in -----------------------------------------------------
def normalize_email(email: str) -> str:
    return email.strip().lower()


def _validate(email: str, password: str) -> str:
    email = normalize_email(email)
    if not EMAIL.match(email) or email.endswith(GUEST_DOMAIN):
        raise HTTPException(400, "Please enter a valid email address.")
    if len(password) < MIN_PASSWORD:
        raise HTTPException(400, f"Password must be at least {MIN_PASSWORD} characters.")
    if len(password) > 200:
        raise HTTPException(400, "Password is too long.")
    return email


def signup(email: str, password: str) -> dict:
    email = _validate(email, password)
    user_id = f"u_{secrets.token_hex(12)}"  # also the owner tag for documents
    if not db.create_user(user_id, email, hash_password(password)):
        raise HTTPException(409, "An account with this email already exists. Please sign in.")
    return {"token": create_token(user_id), "user": {"id": user_id, "email": email, "is_guest": False}}


# --- Guests ----------------------------------------------------------------
GUEST_DOMAIN = "@guest.deepagent"
GUEST_DAYS = 7


def create_guest() -> dict:
    """One-click private account for trying the demo; deleted after GUEST_DAYS."""
    user_id = f"u_{secrets.token_hex(12)}"
    email = f"guest-{user_id[2:10]}{GUEST_DOMAIN}"
    # "!" is not a valid hash, so nobody can sign in to a guest with a password.
    db.create_user(user_id, email, "!", is_guest=True)
    return {"token": create_token(user_id), "user": {"id": user_id, "email": email, "is_guest": True}}


def upgrade_guest(user: dict, email: str, password: str) -> dict:
    """Keep a guest's chats and documents by giving the account a real login."""
    if not user.get("is_guest"):
        raise HTTPException(400, "This account is already registered.")
    email = _validate(email, password)
    if not db.upgrade_guest(user["id"], email, hash_password(password)):
        raise HTTPException(409, "An account with this email already exists.")
    return {"token": create_token(user["id"]), "user": {"id": user["id"], "email": email, "is_guest": False}}


def login(email: str, password: str) -> dict:
    email = normalize_email(email)
    user = db.get_user_by_email(email)
    valid = verify_password(password, user["password_hash"] if user else _DUMMY_HASH)
    if not user or not valid:
        raise HTTPException(401, "Incorrect email or password.")
    return {"token": create_token(user["id"]), "user": {"id": user["id"], "email": user["email"], "is_guest": False}}
