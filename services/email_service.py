"""
ZeptoMail Async Transactional Email Service
Handles secure delivery of OTP verification emails for password resets.
"""

import logging
import httpx
from typing import Optional
from core.config import settings

logger = logging.getLogger("ZeptoMailService")


class ZeptoMailService:
    def __init__(self):
        self.url = settings.ZEPTOMAIL_URL
        self.token = settings.ZEPTOMAIL_SEND_MAIL_TOKEN
        self.from_email = settings.ZEPTOMAIL_FROM_EMAIL
        self.from_name = settings.ZEPTOMAIL_FROM_NAME

    @property
    def is_configured(self) -> bool:
        return bool(self.token and self.token.strip())

    async def send_password_reset_otp(
        self,
        to_email: str,
        otp: str,
        expire_minutes: int = 10
    ) -> bool:
        """
        Sends branded HTML OTP email via ZeptoMail REST API.
        If ZeptoMail token is not yet configured, logs the OTP safely for local development.
        """
        if not self.is_configured:
            logger.warning(
                f"[DEV MODE] ZeptoMail token not configured in .env. "
                f"Generated OTP for '{to_email}' is: {otp} (Expires in {expire_minutes}m)"
            )
            return True

        # Ensure token has prefix if required by ZeptoMail
        auth_header = self.token.strip()
        if not auth_header.startswith("Zoho-enczapikey"):
            auth_header = f"Zoho-enczapikey {auth_header}"

        headers = {
            "Authorization": auth_header,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        html_body = f"""
        <!DOCTYPE html>
        <html>
        <head>
          <meta charset="utf-8">
          <style>
            body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #f8fafc; margin: 0; padding: 20px; }}
            .container {{ max-width: 520px; margin: 0 auto; background: #ffffff; border-radius: 8px; border: 1px solid #e2e8f0; overflow: hidden; }}
            .header {{ background: #1e3a8a; padding: 24px; text-align: center; color: #ffffff; }}
            .header h1 {{ margin: 0; font-size: 20px; font-weight: 600; letter-spacing: 0.5px; }}
            .content {{ padding: 32px 24px; color: #334155; line-height: 1.6; }}
            .otp-box {{ background: #f1f5f9; border-radius: 6px; padding: 18px; text-align: center; margin: 24px 0; border: 1px dashed #cbd5e1; }}
            .otp-code {{ font-size: 32px; font-weight: 700; letter-spacing: 8px; color: #0f172a; font-family: monospace; }}
            .footer {{ background: #f8fafc; padding: 16px; text-align: center; font-size: 12px; color: #64748b; border-top: 1px solid #f1f5f9; }}
          </style>
        </head>
        <body>
          <div class="container">
            <div class="header">
              <h1>MTMC Civic Utilities Platform</h1>
            </div>
            <div class="content">
              <p>Hello,</p>
              <p>You have requested a secure password reset for your MTMC Civic Utilities account. Please use the following 6-digit verification code to complete your password change:</p>
              <div class="otp-box">
                <div class="otp-code">{otp}</div>
              </div>
              <p>This verification code is strictly confidential and valid for <strong>{expire_minutes} minutes</strong>. If you did not initiate this request, please contact the municipal security administrator immediately.</p>
            </div>
            <div class="footer">
              &copy; Mangalagiri-Tadepalli Municipal Corporation &bull; Civic Infrastructure & Planning AI
            </div>
          </div>
        </body>
        </html>
        """

        payload = {
            "from": {
                "address": self.from_email,
                "name": self.from_name
            },
            "to": [
                {
                    "email_address": {
                        "address": to_email,
                        "name": "User"
                    }
                }
            ],
            "subject": "Password Reset Verification Code - MTMC Platform",
            "htmlbody": html_body
        }

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(self.url, headers=headers, json=payload)
                if resp.status_code in (200, 201):
                    logger.info(f"ZeptoMail OTP successfully sent to {to_email}")
                    return True
                else:
                    logger.error(
                        f"ZeptoMail API returned status {resp.status_code}: {resp.text}"
                    )
                    return False
        except Exception as e:
            logger.error(f"Failed to deliver OTP via ZeptoMail: {e}", exc_info=True)
            return False


email_service = ZeptoMailService()
