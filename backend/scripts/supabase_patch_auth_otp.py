#!/usr/bin/env python3
"""
Configure hosted Supabase Auth for OTP-first email flows and disable magic links.

Requires:
  SUPABASE_ACCESS_TOKEN — create at https://supabase.com/dashboard/account/tokens
    (scopes: Auth read/write + Project admin write as needed)

Optional:
  SUPABASE_PROJECT_REF — defaults to your linked project ref if unset.

Usage:
  python supabase_patch_auth_otp.py --dry-run
  python supabase_patch_auth_otp.py --apply
  python supabase_patch_auth_otp.py --apply --otp-only-templates

The Management API surface evolves; this script merges GET → PATCH with safe OTP flags.
"""

from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import urllib.error
import urllib.request
from typing import Any

API = "https://api.supabase.com/v1/projects"

TOKEN_ONLY_CONFIRM = """<h2>Confirm your signup</h2>
<p>Your verification code is:</p>
<p style="font-size:26px;font-weight:700;letter-spacing:6px">{{ .Token }}</p>
<p>This code is single-use and expires shortly.</p>"""

TOKEN_ONLY_MAGIC_LINK = """<h2>Your sign-in code</h2>
<p>Enter this code in the app:</p>
<p style="font-size:26px;font-weight:700;letter-spacing:6px">{{ .Token }}</p>
<p>Do not share this code. It expires shortly.</p>"""

TOKEN_ONLY_RECOVERY = """<h2>Password reset</h2>
<p>Your reset code is:</p>
<p style="font-size:26px;font-weight:700;letter-spacing:6px">{{ .Token }}</p>
<p>If you did not request this, ignore this email.</p>"""


def req(
    method: str,
    url: str,
    *,
    token: str,
    body: dict[str, Any] | None = None,
) -> tuple[int, Any]:
    data = None
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    r = urllib.request.Request(url, method=method, headers=headers, data=data)
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(r, timeout=60, context=ctx) as resp:
            raw = resp.read().decode("utf-8")
            status = resp.status
            return status, json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(msg) if msg.strip() else {"raw": msg}
        except json.JSONDecodeError:
            parsed = {"raw": msg}
        raise RuntimeError(f"HTTP {e.code}: {parsed}") from None


def discover_magic_link_patch(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return PATCH fragments that disable magic links if keys exist on GET payload."""

    patch: dict[str, Any] = {}
    # Flat keys observed / rumored on hosted Management API
    for key in (
        "magic_link_enabled",
        "external_email_magic_link_enabled",
        "email_magic_link_enabled",
    ):
        if key in cfg:
            patch[key] = False
    # Nested email provider (some API versions)
    email = cfg.get("email")
    if isinstance(email, dict) and "magic_link_enabled" in email:
        patch["email"] = {**email, "magic_link_enabled": False}
    return patch


def main() -> int:
    parser = argparse.ArgumentParser(description="Patch Supabase Auth for OTP-only email flows.")
    parser.add_argument("--dry-run", action="store_true", help="Fetch config and print planned PATCH.")
    parser.add_argument("--apply", action="store_true", help="Apply PATCH via Management API.")
    parser.add_argument(
        "--otp-only-templates",
        action="store_true",
        help="Overwrite confirmation / magic-link / recovery templates with {{ .Token }} only (no links).",
    )
    parser.add_argument(
        "--force-disable-magic-link",
        action="store_true",
        help="Also send magic_link_enabled=false and external_email_magic_link_enabled=false even if absent from GET (may 400 on older projects).",
    )
    args = parser.parse_args()

    token = os.environ.get("SUPABASE_ACCESS_TOKEN", "").strip()
    ref = os.environ.get("SUPABASE_PROJECT_REF", "").strip()

    if not ref:
        print("Missing SUPABASE_PROJECT_REF (your project ref, e.g. abcdxyz).", file=sys.stderr)
        return 2

    if not token:
        print(
            "Missing SUPABASE_ACCESS_TOKEN. Create one under Dashboard → Account → Access Tokens.",
            file=sys.stderr,
        )
        return 2

    url = f"{API}/{ref}/config/auth"
    print(f"GET  {url}")
    _, cfg = req("GET", url, token=token)

    patch: dict[str, Any] = {
        # Require explicit email verification — aligns with OTP signup flow
        "mailer_autoconfirm": False,
        "mailer_allow_unverified_email_sign_ins": False,
        # OTP tuning (seconds / digits); hosted defaults vary
        "mailer_otp_exp": 600,
        "mailer_otp_length": 6,
    }
    patch.update(discover_magic_link_patch(cfg))

    if args.force_disable_magic_link:
        patch["magic_link_enabled"] = False
        patch["external_email_magic_link_enabled"] = False

    if args.otp_only_templates:
        patch["mailer_templates_confirmation_content"] = TOKEN_ONLY_CONFIRM
        patch["mailer_templates_magic_link_content"] = TOKEN_ONLY_MAGIC_LINK
        patch["mailer_templates_recovery_content"] = TOKEN_ONLY_RECOVERY

    print("\nPlanned PATCH keys:", sorted(patch.keys()))

    if args.dry_run or not args.apply:
        print("\nDry run — PATCH body:")
        print(json.dumps(patch, indent=2))
        if not args.apply:
            print("\nRe-run with --apply to execute.")
        return 0

    print("\nPATCH applying…")
    status, body = req("PATCH", url, token=token, body=patch)
    print(f"HTTP {status}")
    print(json.dumps(body, indent=2)[:8000])
    print("\nDone. Test signup + login OTP in the app; Auth logs should show /otp & verify traffic.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
