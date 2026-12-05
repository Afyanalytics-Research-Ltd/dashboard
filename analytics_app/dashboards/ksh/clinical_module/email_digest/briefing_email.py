"""
briefing_email.py — emails Today's Briefing from the clinical dashboard sidebar.

The selected sidebar view decides who receives the report:
  Head of Clinician -> DIGEST_RECIPIENTS
  Clinician         -> DIGEST_RECIPIENTS_CLINICIANS

Both are comma-separated values in dashboard/.env, alongside the EMAIL_* settings
used by facility_utilization/notifier.py. The report holds hospital-level
figures only, never patient-level records.
"""

import os
import smtplib
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from html import escape
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

RECIPIENT_SETTINGS = {
    "Head of Clinician": "DIGEST_RECIPIENTS",
    "Clinician":         "DIGEST_RECIPIENTS_CLINICIANS",
}

_ACTION_COLORS = {
    "ORDER NOW":       "#C53030",
    "ORDER THIS WEEK": "#D97706",
    "MONITOR":         "#0072CE",
}


def _load_env() -> None:
    if load_dotenv is not None:
        # email_digest -> clinical_module -> ksh -> dashboards -> analytics_app -> dashboard
        # override=True so an updated .env applies without restarting the app.
        load_dotenv(Path(__file__).resolve().parents[5] / ".env", override=True)


def _email_config() -> dict:
    return dict(
        host=os.getenv("EMAIL_HOST", "smtp.gmail.com").strip(),
        port=int(os.getenv("EMAIL_PORT", "587").strip()),
        use_tls=os.getenv("EMAIL_USE_TLS", "true").strip().lower() != "false",
        user=os.getenv("EMAIL_HOST_USER", "").strip(),
        password=os.getenv("EMAIL_HOST_PASSWORD", "").strip(),
        sender=os.getenv("DEFAULT_FROM_EMAIL", "").strip(),
    )


def get_recipients(role: str) -> list:
    raw = os.getenv(RECIPIENT_SETTINGS.get(role, ""), "")
    return [e.strip() for e in raw.split(",") if e.strip()]


def build_briefing_html(snapshot: dict, today: str) -> str:
    headline_rows = "".join(
        f"""
        <tr>
          <td style="padding:12px 24px;border-bottom:1px solid #EBF3FB;font-size:13px;color:#003467">
            {escape(item["label"])}
            <div style="font-size:11px;color:#6B8CAE;margin-top:2px">{escape(item.get("hint", ""))}</div>
          </td>
          <td style="padding:12px 24px;border-bottom:1px solid #EBF3FB;font-size:16px;font-weight:800;
            color:{item.get("accent_color", "#003467")};text-align:right;white-space:nowrap">{escape(item["value"])}</td>
        </tr>"""
        for item in snapshot["headline"]
    )

    signal_rows = "".join(
        f"""
        <tr>
          <td style="padding:10px 24px;border-bottom:1px solid #EBF3FB">
            <div style="font-size:13px;font-weight:700;color:#A32D2D">{escape(title)}</div>
            <div style="font-size:12px;color:#4B5563;line-height:1.5;margin-top:3px">{escape(body)}</div>
          </td>
        </tr>"""
        for title, body in snapshot["signals"]
    ) or """
        <tr>
          <td style="padding:10px 24px;border-bottom:1px solid #EBF3FB;font-size:12px;color:#4B5563">
            No signals require attention today.
          </td>
        </tr>"""

    action_rows = "".join(
        f"""
        <tr>
          <td style="padding:10px 24px;border-bottom:1px solid #EBF3FB">
            <div style="font-size:10px;font-weight:800;letter-spacing:0.8px;
              color:{_ACTION_COLORS.get(item["action"], "#6B7280")}">{escape(item["action"])}</div>
            <div style="font-size:13px;font-weight:700;color:#003467;margin-top:3px">{escape(item["canonical_name"])}</div>
            <div style="font-size:12px;color:#4B5563;line-height:1.5;margin-top:3px">{escape(item["reason"])}</div>
          </td>
        </tr>"""
        for item in snapshot["actions"]
    )

    def _label(text: str) -> str:
        return f"""
        <tr>
          <td colspan="2" style="padding:18px 24px 6px;font-size:9px;font-weight:800;
            color:#0072CE;text-transform:uppercase;letter-spacing:2px">{text}</td>
        </tr>"""

    return f"""<!DOCTYPE html>
<html>
<head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
</head>
<body style="margin:0;padding:0;background:#F4F8FC;
  font-family:'Helvetica Neue',Helvetica,Arial,sans-serif">
  <table width="100%" cellpadding="0" cellspacing="0" style="padding:32px 12px">
    <tr><td>
      <table width="600" cellpadding="0" cellspacing="0"
        style="max-width:600px;margin:0 auto;background:#fff;
        border-radius:8px;border:1px solid #D6E4F0;overflow:hidden">
        <tr>
          <td colspan="2" style="padding:20px 24px;background:#003467">
            <div style="font-size:9px;font-weight:700;color:#7FB3E0;
              text-transform:uppercase;letter-spacing:2px">
              Kisumu Specialists Hospital &middot; Clinical Analytics
            </div>
            <div style="font-size:20px;font-weight:800;color:#fff;margin-top:4px">Today's Briefing</div>
            <div style="font-size:11px;color:#7FB3E0;margin-top:2px">{today}</div>
          </td>
        </tr>
        {_label("Headline numbers")}
        {headline_rows}
        {_label("Signals requiring attention")}
        <tr><td colspan="2"><table width="100%" cellpadding="0" cellspacing="0">{signal_rows}</table></td></tr>
        {_label("Priority actions")}
        <tr><td colspan="2"><table width="100%" cellpadding="0" cellspacing="0">{action_rows}</table></td></tr>
        <tr>
          <td colspan="2" style="padding:14px 24px;font-size:10px;color:#8AA5BF;text-align:center">
            Afya Analytics &middot; Data from Sep 2024 to present
          </td>
        </tr>
      </table>
    </td></tr>
  </table>
</body>
</html>"""


def build_briefing_text(snapshot: dict, today: str) -> str:
    lines = [f"Today's Briefing - Kisumu Specialists Hospital - {today}", "", "HEADLINE NUMBERS"]
    lines += [f"- {i['label']}: {i['value']} ({i.get('hint', '')})" for i in snapshot["headline"]]
    lines += ["", "SIGNALS REQUIRING ATTENTION"]
    lines += [f"- {title}: {body}" for title, body in snapshot["signals"]] or ["- None today."]
    lines += ["", "PRIORITY ACTIONS"]
    lines += [f"- {i['action']}: {i['canonical_name']} - {i['reason']}" for i in snapshot["actions"]]
    return "\n".join(lines)


def send_briefing(role: str, load_snapshot) -> tuple:
    """Emails the briefing to the role's recipients. Returns (success, message)."""
    _load_env()

    to_list = get_recipients(role)
    if not to_list:
        setting = RECIPIENT_SETTINGS.get(role, "recipient list")
        return False, f"No {role} recipients configured. Add {setting} to .env."

    cfg = _email_config()
    if not cfg["user"] or not cfg["password"]:
        return False, "Email login is not configured. Set EMAIL_HOST_USER and EMAIL_HOST_PASSWORD in .env."

    try:
        snapshot = load_snapshot()
    except Exception as exc:
        return False, f"Report not sent. Briefing data could not be loaded: {exc}"

    # A failed query reads as 0 on the page; never email those as real figures.
    incomplete = [e.split(":", 1)[0] for e in snapshot["load_errors"]] + snapshot["missing"]
    if incomplete:
        return False, f"Report not sent. Briefing data is incomplete: {', '.join(incomplete)}."

    today = datetime.now().strftime("%d %b %Y")
    sender = cfg["sender"] or cfg["user"]

    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"Today's Briefing | Kisumu Specialists Hospital | {today}"
    msg["From"] = sender
    msg["To"] = ", ".join(to_list)
    msg.attach(MIMEText(build_briefing_text(snapshot, today), "plain", "utf-8"))
    msg.attach(MIMEText(build_briefing_html(snapshot, today), "html", "utf-8"))

    try:
        with smtplib.SMTP(cfg["host"], cfg["port"], timeout=20) as server:
            if cfg["use_tls"]:
                server.starttls()
            server.login(cfg["user"], cfg["password"])
            server.sendmail(sender, to_list, msg.as_string())
    except (smtplib.SMTPAuthenticationError, smtplib.SMTPServerDisconnected):
        return False, "Report not sent. The mail server rejected the email login. Check EMAIL_HOST_USER and EMAIL_HOST_PASSWORD in .env."
    except Exception as exc:
        return False, f"Report not sent: {exc}"

    count = len(to_list)
    return True, f"Briefing sent to {count} recipient{'s' if count != 1 else ''}."
