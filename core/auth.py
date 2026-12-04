import re
import json
import logging
from typing import Optional, Dict, Any

import jwt
from datetime import datetime, timedelta, timezone
from fastapi import HTTPException, Depends, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from core.config import settings


logger = logging.getLogger("GeoUtilityAuth")
security = HTTPBearer(auto_error=False)

# JWT Configuration from core/config.py
JWT_SECRET = settings.JWT_SECRET
JWT_ALGORITHM = settings.JWT_ALGORITHM
ACCESS_TOKEN_EXPIRE_MINUTES = settings.ACCESS_TOKEN_EXPIRE_MINUTES
REFRESH_TOKEN_EXPIRE_DAYS = settings.REFRESH_TOKEN_EXPIRE_DAYS


DEVELOPER_ROLE_ID = 3


def _normalize_permissions(raw: Any) -> Dict[str, Any]:
    """Ensures role permissions (dict or JSONB string from asyncpg) are returned as a dict."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def verify_token(token: str) -> Dict[str, Any]:
    """
    Decodes and validates a Supabase JWT or development bearer token.
    """
    jwt_secret = settings.JWT_SECRET

    # Supabase JWT Token Decoding (PyJWT decode is fast CPU-only; kept synchronous)
    try:
        if not jwt_secret:
            raise HTTPException(status_code=500, detail="JWT_SECRET is not configured on the server.")
        # Verify signature strictly using JWT_SECRET
        payload = jwt.decode(
            token,
            jwt_secret,
            algorithms=[settings.JWT_ALGORITHM],
            options={"verify_aud": False}
        )
        # Block refresh tokens from being used as access tokens
        if payload.get("type") != "access":
            raise HTTPException(status_code=401, detail="Invalid token type: expected access token.")

        user_id = payload.get("sub")
        email = payload.get("email")
        role_id = payload.get("role_id")
        municipal_role = payload.get("role")
        permissions = _normalize_permissions(payload.get("permissions", {}))

        return {
            "sub": user_id,
            "user_id": user_id,
            "email": email,
            "role_id": role_id,
            "role": municipal_role,
            "municipal_role": municipal_role,
            "permissions": permissions,
            "raw_payload": payload
        }
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Authentication token has expired.")
    except jwt.InvalidTokenError as e:
        logger.warning(f"Invalid Supabase JWT: {e}")
        raise HTTPException(status_code=401, detail=f"Invalid authentication token: {str(e)}")


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)
) -> Dict[str, Any]:
    """
    Strictly verifies that the caller provided a valid, non-expired Bearer access token.
    Throws 401 Unauthorized if the token is missing or invalid.
    """
    if not credentials or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please provide a valid Bearer token.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    return verify_token(credentials.credentials)


def validate_password_strength(password: str) -> tuple[bool, str]:
    """
    Validates password complexity:
    - Minimum 8 characters
    - At least 1 uppercase letter (A-Z)
    - At least 1 lowercase letter (a-z)
    - At least 1 number (0-9)
    - At least 1 special character (!@#$%^&* etc.)
    """
    if len(password) < 8:
        return False, "Password must be at least 8 characters long."

    if not re.search(r"[A-Z]", password):
        return False, "Password must contain at least one uppercase letter (A-Z)."

    if not re.search(r"[a-z]", password):
        return False, "Password must contain at least one lowercase letter (a-z)."

    if not re.search(r"\d", password):
        return False, "Password must contain at least one number (0-9)."

    if not re.search(r"[!@#$%^&*(),.?\":{}|<>\-_=+/\\\[\]`~]", password):
        return False, "Password must contain at least one special character (!@#$%^&* etc.)."

    return True, "Password is valid."


# ==========================================
# JWT Token Generation & Verification
# ==========================================
def require_permission(permission_name: str):
    """
    Dynamic RBAC guard: allows access ONLY if the user's role in DB
    grants `permission_name: True`.
    """
    async def permission_checker(current_user: Dict[str, Any] = Depends(get_current_user)):
        perms = _normalize_permissions(current_user.get("permissions"))
        if not perms.get(permission_name, False):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access denied. Missing required permission: '{permission_name}'"
            )
        return current_user
    return permission_checker


def require_strict_developer(permission_name: Optional[str] = None):
    """
    Strict Developer-only guard: allows access ONLY when the caller is
    verified in live DB as role_id == 3 ('Developer') and holds `permission_name`.
    Rejects deleted/demoted users even if their JWT has not yet expired.
    """
    async def developer_checker(current_user: Dict[str, Any] = Depends(get_current_user)):
        try:
            token_role_id = int(current_user.get("role_id", -1))
        except (TypeError, ValueError):
            token_role_id = -1

        if token_role_id != DEVELOPER_ROLE_ID:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied. Strictly Developer access required."
            )

        user_id = current_user.get("user_id")
        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication token payload."
            )

        from database.connection import get_conn

        async with get_conn() as conn:
            row = await conn.fetchrow(
                """
                SELECT d.dev_id AS user_id, d.role_id, r.role, r.permissions
                FROM developers d
                JOIN roles r ON d.role_id = r.role_id
                WHERE d.dev_id = $1;
                """,
                str(user_id),
            )

        if not row:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Developer account no longer exists."
            )

        db_perms = _normalize_permissions(row["permissions"])
        if int(row["role_id"]) != DEVELOPER_ROLE_ID or str(row["role"]).strip().lower() != "developer":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied. Strictly Developer access required."
            )

        if permission_name and not db_perms.get(permission_name, False):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access denied. Missing required permission: '{permission_name}'"
            )

        updated_user = dict(current_user)
        updated_user["role_id"] = int(row["role_id"])
        updated_user["role"] = row["role"]
        updated_user["permissions"] = db_perms
        return updated_user

    return developer_checker


# Alias for developer-only endpoints (strictly role_id == 3 + can_manage_users)
require_developer = require_strict_developer("can_manage_users")

MLOPS_AUTHORIZED_ROLE_IDS = {2, 3}  # Role 2: Executive Engineer, Role 3: Developer


def require_mlops_authorized():
    """
    Strict MLOps access guard: allows access ONLY to users with
    role_id == 2 (Executive Engineer) or role_id == 3 (Developer).
    Rejects role_id == 1 (Commissioner) and all other roles with HTTP 403.
    """
    async def mlops_guard(current_user: Dict[str, Any] = Depends(get_current_user)):
        try:
            token_role_id = int(current_user.get("role_id", -1))
        except (TypeError, ValueError):
            token_role_id = -1

        if token_role_id not in MLOPS_AUTHORIZED_ROLE_IDS:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied. Only Executive Engineers (Role 2) and Developers (Role 3) are authorized to execute MLOps operations."
            )

        user_id = current_user.get("user_id")
        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication token payload."
            )

        from database.connection import get_conn

        try:
            async with get_conn() as conn:
                row = await conn.fetchrow(
                    """
                    SELECT d.dev_id AS user_id, d.role_id, r.role, r.permissions
                    FROM developers d
                    JOIN roles r ON d.role_id = r.role_id
                    WHERE d.dev_id = $1
                    UNION ALL
                    SELECT u.user_id, u.role_id, r.role, r.permissions
                    FROM users u
                    JOIN roles r ON u.role_id = r.role_id
                    WHERE u.user_id = $1
                    LIMIT 1;
                    """,
                    str(user_id)
                )

            if not row:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="User account no longer exists."
                )

            db_role_id = int(row["role_id"])
            if db_role_id not in MLOPS_AUTHORIZED_ROLE_IDS:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Access denied. Only Executive Engineers (Role 2) and Developers (Role 3) are authorized to execute MLOps operations."
                )

            updated_user = dict(current_user)
            updated_user["role_id"] = db_role_id
            updated_user["role"] = row["role"]
            updated_user["permissions"] = _normalize_permissions(row["permissions"])
            return updated_user
        except ConnectionError:
            # Fall back to cryptographically verified JWT claims if DB pool is uninitialized
            return current_user

    return mlops_guard


def create_access_token(user_data: Dict[str, Any]) -> str:
    """
    Generates a 15-minute access token containing user identity claims.
    Never includes password or sensitive hashes.
    """
    now = datetime.now(timezone.utc)
    expire = now + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)

    payload = {
        "sub": str(user_data.get("user_id")),
        "username": str(user_data.get("username")),
        "role_id": int(user_data.get("role_id", 1)),
        "email": str(user_data.get("email")),
        "created_at": str(user_data.get("created_at")),
        "role": str(user_data.get("role")),
        "permissions": _normalize_permissions(user_data.get("permissions")),
        "type": "access",
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp())
    }

    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def create_refresh_token(user_id: str) -> str:
    """
    Generates a 7-day refresh token used solely to refresh expired access tokens.
    """
    now = datetime.now(timezone.utc)
    expire = now + timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)

    payload = {
        "sub": str(user_id),
        "type": "refresh",
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp())
    }

    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def verify_refresh_token(token: str) -> str:
    """
    Verifies a refresh token and returns the user_id (sub).
    Raises HTTPException 401 if expired or forged.
    """
    try:
        payload = jwt.decode(
            token,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM],
            options={"verify_aud": False}
        )
        if payload.get("type") != "refresh":
            raise HTTPException(status_code=401, detail="Invalid token type: expected refresh token.")

        user_id = payload.get("sub")
        if not user_id:
            raise HTTPException(status_code=401, detail="Invalid refresh token payload.")

        return user_id
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Refresh token has expired. Please log in again.")
    except jwt.InvalidTokenError as e:
        raise HTTPException(status_code=401, detail=f"Invalid refresh token: {str(e)}")
