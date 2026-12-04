# This module handles authentication, role creation, account creation, and municipal user settings
import asyncio
import json
import secrets
import hashlib
import datetime
import bcrypt
from typing import Dict, Any
from fastapi import APIRouter, HTTPException, Depends, status
from core.config import settings
from core.auth import (
    get_current_user,
    create_access_token,
    create_refresh_token,
    verify_refresh_token,
    require_permission,
    require_strict_developer,
    validate_password_strength,
)
from schemas.api_models import (
    ChangePasswordRequest,
    SettingsUpdateRequest,
    LoginRequest,
    LoginResponse,
    RefreshTokenRequest,
    RefreshTokenResponse,
    CreateAccountRequest,
    CreateAccountResponse,
    CreatedUserOut,
    CreateRoleRequest,
    DeleteUsersRequest,
    DeleteUsersResponse,
    AuthMeResponse,
    RequestOtpRequest,
    ConfirmResetPasswordRequest,
    AuthMessageResponse,
)
from services.email_service import email_service
from routes.deps import db_manager

router = APIRouter(tags=["Authentication & Settings"])


def _hash_password_sync(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(12)).decode("utf-8")


def _check_password_sync(plain_password: str, stored_hash: str) -> bool:
    return bcrypt.checkpw(plain_password.encode("utf-8"), stored_hash.encode("utf-8"))


@router.post(
    "/api/auth/create-account",
    response_model=CreateAccountResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_strict_developer("can_manage_users"))]  # 🔒 STRICTLY DEVELOPER (role_id == 3) ONLY
)
async def create_account(payload: CreateAccountRequest):
    """
    Creates a new user account.
    Strictly accessible ONLY by a Developer.
    """
    clean_email = payload.email.strip().lower()
    clean_username = payload.username.strip()

    # 1. Validate password complexity (8+ chars, uppercase, lowercase, digit, special char)
    is_valid, msg = validate_password_strength(payload.password)
    if not is_valid:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=msg)

    async with db_manager.get_conn() as conn:
        # 2. Verify role_id exists in roles table
        role_row = await conn.fetchrow("SELECT role FROM roles WHERE role_id = $1;", payload.role_id)
        if not role_row:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid role_id: {payload.role_id}. Role does not exist."
            )

        # 3. Check if email is already registered in either users or developers
        existing = await conn.fetchrow(
            """
            SELECT 1 FROM users WHERE LOWER(email) = $1
            UNION ALL
            SELECT 1 FROM developers WHERE LOWER(email) = $1
            LIMIT 1;
            """,
            clean_email,
        )
        if existing:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"An account with email '{clean_email}' already exists."
            )

        # 4. Hash password with bcrypt (12 rounds) off the event loop
        hashed_password = await asyncio.to_thread(_hash_password_sync, payload.password)

        # 5. Route role_id == 3 to developers (DEV-X), all other roles to users (SUDF-X)
        target_table = "developers" if payload.role_id == 3 else "users"
        id_col = "dev_id AS user_id" if payload.role_id == 3 else "user_id"
        new_user = await conn.fetchrow(
            f"""
            INSERT INTO {target_table} (username, role_id, email, hashed_password)
            VALUES ($1, $2, $3, $4)
            RETURNING {id_col}, created_at;
            """,
            clean_username, payload.role_id, clean_email, hashed_password
        )

    return CreateAccountResponse(
        status="SUCCESS",
        message=f"Account created successfully for {clean_username}.",
        user=CreatedUserOut(
            user_id=new_user["user_id"],
            username=clean_username,
            role_id=payload.role_id,
            email=clean_email,
            created_at=str(new_user["created_at"])
        )
    )


@router.post(
    "/api/auth/create-role",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_strict_developer("can_manage_roles"))]  # 🔒 STRICTLY DEVELOPER (role_id == 3) ONLY
)
async def create_role(payload: CreateRoleRequest):
    """Strictly allows Developer (role_id: 3) to add or update a role + permissions."""
    async with db_manager.get_conn() as conn:
        await conn.execute(
            """
            INSERT INTO roles (role_id, role, permissions)
            VALUES ($1, $2, $3::jsonb)
            ON CONFLICT (role_id) DO UPDATE
            SET role = EXCLUDED.role, permissions = EXCLUDED.permissions;
            """,
            payload.role_id, payload.role.strip(), json.dumps(payload.permissions)
        )
    return {
        "status": "SUCCESS",
        "role_id": payload.role_id,
        "role": payload.role.strip(),
        "permissions": payload.permissions
    }


@router.delete(
    "/api/auth/users",
    response_model=DeleteUsersResponse,
    status_code=status.HTTP_200_OK,
)
async def delete_users(
    payload: DeleteUsersRequest,
    current_user: Dict[str, Any] = Depends(require_strict_developer("can_delete_users")),
):
    """
    Deletes one or multiple existing users atomically.
    Strictly accessible ONLY by a verified Developer (role_id: 3) with 'can_delete_users'.
    Blocks self-deletion and deletion of the last remaining Developer account.
    """
    target_ids = payload.resolved_user_ids()
    if not target_ids:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide at least one valid user_id (via 'user_id' or 'user_ids').",
        )
    if len(target_ids) > 100:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot delete more than 100 users in a single request.",
        )

    caller_id = str(current_user.get("user_id", "")).strip()
    if caller_id in target_ids:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Developers cannot delete their own active account.",
        )

    req_dev_ids = [uid for uid in target_ids if uid.startswith("DEV-")]
    req_user_ids = [uid for uid in target_ids if not uid.startswith("DEV-")]

    async with db_manager.get_conn() as conn:
        dev_rows = (
            await conn.fetch(
                "SELECT dev_id FROM developers WHERE dev_id = ANY($1::text[]) FOR UPDATE;",
                req_dev_ids,
            )
            if req_dev_ids
            else []
        )
        user_rows = (
            await conn.fetch(
                "SELECT user_id FROM users WHERE user_id = ANY($1::text[]) FOR UPDATE;",
                req_user_ids,
            )
            if req_user_ids
            else []
        )

        found_dev_ids = [r["dev_id"] for r in dev_rows]
        found_user_ids = [r["user_id"] for r in user_rows]
        found_ids = found_dev_ids + found_user_ids

        if not found_ids:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No matching users or developers found for deletion.",
            )

        found_set = set(found_ids)
        not_found_ids = [uid for uid in target_ids if uid not in found_set]

        if found_dev_ids:
            dev_count_row = await conn.fetchrow("SELECT COUNT(*) AS cnt FROM developers;")
            total_devs = int(dev_count_row["cnt"]) if dev_count_row else 0
            if (total_devs - len(found_dev_ids)) < 1:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Cannot delete the last remaining Developer account.",
                )

        deleted_ids = []
        if found_dev_ids:
            del_devs = await conn.fetch(
                "DELETE FROM developers WHERE dev_id = ANY($1::text[]) RETURNING dev_id;",
                found_dev_ids,
            )
            deleted_ids.extend(r["dev_id"] for r in del_devs)
        if found_user_ids:
            del_users = await conn.fetch(
                "DELETE FROM users WHERE user_id = ANY($1::text[]) RETURNING user_id;",
                found_user_ids,
            )
            deleted_ids.extend(r["user_id"] for r in del_users)

    return DeleteUsersResponse(
        status="SUCCESS",
        message=f"Deleted {len(deleted_ids)} user(s) successfully.",
        deleted_count=len(deleted_ids),
        deleted_user_ids=deleted_ids,
        not_found_user_ids=not_found_ids,
    )


@router.post("/api/auth/login", response_model=LoginResponse)
async def login(payload: LoginRequest):
    """
    Authenticates a user via email and plain-text password.
    Returns a 15-minute access token and a 7-day refresh token.
    """
    clean_email = payload.email.strip().lower()

    # 1. Fetch account by email from developers or users in PostgreSQL
    async with db_manager.get_conn() as conn:
        user = await conn.fetchrow(
            """
            SELECT d.dev_id AS user_id, d.username, d.role_id, r.role, r.permissions,
                   d.email, d.hashed_password, d.created_at
            FROM developers d
            JOIN roles r ON d.role_id = r.role_id
            WHERE LOWER(d.email) = $1
            UNION ALL
            SELECT u.user_id, u.username, u.role_id, r.role, r.permissions,
                   u.email, u.hashed_password, u.created_at
            FROM users u
            JOIN roles r ON u.role_id = r.role_id
            WHERE LOWER(u.email) = $1
            LIMIT 1;
            """,
            clean_email
        )

    # 2. Check if user exists
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password."
        )

    user_dict = dict(user)

    # 3. Compare password with bcrypt hash off the event loop
    stored_hash = user_dict.get("hashed_password") or ""
    is_valid_pw = await asyncio.to_thread(_check_password_sync, payload.password, stored_hash)
    if not is_valid_pw:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password."
        )

    # 4. Generate both tokens
    access_token = create_access_token(user_dict)
    refresh_token = create_refresh_token(user_dict["user_id"])

    return LoginResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer"
    )


@router.post("/api/auth/refresh", response_model=RefreshTokenResponse)
async def refresh_token_endpoint(payload: RefreshTokenRequest):
    """
    Validates a 7-day refresh token and issues a fresh 15-minute access token.
    No password re-entry required.
    """
    # 1. Validate the refresh token signature & 7-day expiry
    user_id = verify_refresh_token(payload.refresh_token)

    # 2. Confirm the account still exists in developers or users
    async with db_manager.get_conn() as conn:
        user = await conn.fetchrow(
            """
            SELECT d.dev_id AS user_id, d.username, d.role_id, r.role, r.permissions,
                   d.email, d.created_at
            FROM developers d
            JOIN roles r ON d.role_id = r.role_id
            WHERE d.dev_id = $1
            UNION ALL
            SELECT u.user_id, u.username, u.role_id, r.role, r.permissions,
                   u.email, u.created_at
            FROM users u
            JOIN roles r ON u.role_id = r.role_id
            WHERE u.user_id = $1
            LIMIT 1;
            """,
            user_id
        )

    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account no longer exists."
        )

    # 3. Issue a brand new 15-minute access token
    new_access_token = create_access_token(dict(user))
    new_refresh_token = create_refresh_token(user["user_id"])
    return RefreshTokenResponse(
        access_token=new_access_token,
        refresh_token=new_refresh_token,
        token_type="bearer"
    )


@router.get("/api/auth/me", response_model=AuthMeResponse)
async def get_auth_user(current_user: Dict[str, Any] = Depends(get_current_user)):
    """Returns current authenticated user's id, email, role_id, and role."""
    return AuthMeResponse(
        user_id=current_user["user_id"],
        email=current_user["email"],
        role_id=current_user["role_id"],
        role=current_user["role"],
    )



# ==============================================================================
# Enterprise Self-Service Password Recovery via ZeptoMail OTP
# ==============================================================================
@router.post(
    "/api/auth/forgot-password/request-otp",
    response_model=AuthMessageResponse,
    status_code=status.HTTP_200_OK
)
async def request_password_reset_otp(payload: RequestOtpRequest):
    """
    Initiates self-service password recovery by generating a cryptographically
    secure 6-digit OTP and sending it to the user's email via ZeptoMail.
    """
    clean_email = payload.email.strip().lower()

    async with db_manager.get_conn() as conn:
        # Check if email exists in developers or users table
        user_row = await conn.fetchrow("""
            SELECT dev_id AS user_id, email FROM developers WHERE LOWER(email) = $1
            UNION ALL
            SELECT user_id, email FROM users WHERE LOWER(email) = $1
            LIMIT 1;
        """, clean_email)

        # To prevent account enumeration attacks, return identical message even if email not found
        if not user_row:
            return AuthMessageResponse(
                status="SUCCESS",
                message="If this email is registered in our platform, a verification code has been sent."
            )

        # Generate cryptographically secure 6-digit OTP
        otp = f"{secrets.randbelow(900000) + 100000:06d}"
        hashed_otp = hashlib.sha256(otp.encode("utf-8")).hexdigest()
        expire_mins = getattr(settings, "OTP_EXPIRE_MINUTES", 10)

        # Invalidate any existing unused OTPs for this email
        await conn.execute("""
            UPDATE password_reset_otps 
            SET is_used = TRUE 
            WHERE LOWER(email) = $1 AND is_used = FALSE;
        """, clean_email)

        # Insert fresh OTP record with expiration
        await conn.execute("""
            INSERT INTO password_reset_otps (email, hashed_otp, expires_at)
            VALUES ($1, $2, NOW() + ($3 || ' minutes')::INTERVAL);
        """, clean_email, hashed_otp, str(expire_mins))

    # Send OTP asynchronously via ZeptoMail
    asyncio.create_task(email_service.send_password_reset_otp(
        to_email=clean_email,
        otp=otp,
        expire_minutes=expire_mins
    ))

    return AuthMessageResponse(
        status="SUCCESS",
        message="If this email is registered in our platform, a verification code has been sent."
    )


@router.post(
    "/api/auth/forgot-password/confirm-reset",
    response_model=AuthMessageResponse,
    status_code=status.HTTP_200_OK
)
async def confirm_password_reset(payload: ConfirmResetPasswordRequest):
    """
    Validates the supplied OTP against hashed storage and updates the user's
    password securely in PostgreSQL with bcrypt hashing (12 rounds).
    """
    clean_email = payload.email.strip().lower()
    clean_otp = payload.otp.strip()

    # 1. Validate new password strength
    is_valid, msg = validate_password_strength(payload.new_password)
    if not is_valid:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=msg)

    async with db_manager.get_conn() as conn:
        # 2. Query latest active OTP record for this email
        otp_row = await conn.fetchrow("""
            SELECT id, hashed_otp, attempts, expires_at, is_used
            FROM password_reset_otps
            WHERE LOWER(email) = $1 AND is_used = FALSE
            ORDER BY created_at DESC
            LIMIT 1;
        """, clean_email)

        if not otp_row:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No active password reset request found for this email. Please request a new code."
            )

        now = datetime.datetime.now(datetime.timezone.utc)
        expires_at = otp_row["expires_at"]
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=datetime.timezone.utc)

        # 3. Check expiration
        if now > expires_at:
            await conn.execute("UPDATE password_reset_otps SET is_used = TRUE WHERE id = $1;", otp_row["id"])
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Verification code has expired. Please request a new code."
            )

        # 4. Check brute-force attempts limit (max 3)
        if int(otp_row["attempts"]) >= 3:
            await conn.execute("UPDATE password_reset_otps SET is_used = TRUE WHERE id = $1;", otp_row["id"])
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many failed attempts. This verification code has been invalidated. Please request a new one."
            )

        # 5. Verify OTP hash
        entered_hash = hashlib.sha256(clean_otp.encode("utf-8")).hexdigest()
        if entered_hash != otp_row["hashed_otp"]:
            await conn.execute(
                "UPDATE password_reset_otps SET attempts = attempts + 1 WHERE id = $1;",
                otp_row["id"]
            )
            remaining = 3 - (int(otp_row["attempts"]) + 1)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid verification code. {max(0, remaining)} attempt(s) remaining."
            )

        # 6. OTP is verified! Mark as burned/used immediately
        await conn.execute("UPDATE password_reset_otps SET is_used = TRUE WHERE id = $1;", otp_row["id"])

        # 7. Hash new password with bcrypt (12 rounds) off the event loop
        new_hashed = await asyncio.to_thread(_hash_password_sync, payload.new_password)

        # 8. Update in developers or users table
        await conn.execute(
            "UPDATE developers SET hashed_password = $1 WHERE LOWER(email) = $2;",
            new_hashed, clean_email
        )
        await conn.execute(
            "UPDATE users SET hashed_password = $1 WHERE LOWER(email) = $2;",
            new_hashed, clean_email
        )

    return AuthMessageResponse(
        status="SUCCESS",
        message="Password changed successfully."
    )



