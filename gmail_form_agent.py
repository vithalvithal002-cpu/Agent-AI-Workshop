"""Email-triggered agent: someone emails an Excel/CSV file -> students get registered.

Send an email to your Gmail with 'BLDEAAgent' in the subject and a .xlsx or .csv
file attached. The agent downloads the file, runs the form team
(Collector -> Checker -> Filler) and emails the report back.
Old emails are ignored, and you approve (y/n) before anything happens.
"""
import email
import imaplib
import smtplib
import time
from email.message import EmailMessage
from email.utils import parseaddr
from pathlib import Path

import anthropic

# Reuse the Gmail parts of the reply agent...
from reply_agent import (GMAIL_ADDRESS, GMAIL_APP_PASSWORD, KEYWORD, connect, decode,
                         get_start_uid, should_skip)
# ...and the Excel/CSV form team
from excel_form_team import REPORT_FILE, read_data, register_all, save_report

HERE = Path(__file__).parent
DOWNLOADS = HERE / "email_files"  # attachments are saved here
CHECK_EVERY = 30                  # seconds between inbox checks
MAX_SIZE = 2 * 1024 * 1024        # ignore attachments bigger than 2 MB

# Who may send files to the agent?
ALLOW_SELF = True     # True: you can email the file to yourself
ALLOW_OTHERS = True   # True: friends / teachers can email you the file
ALLOWED_SENDERS = []  # optional safe list, e.g. ["teacher@gmail.com"]. Empty = anyone.


def sender_allowed(sender):
    sender = sender.lower()
    if sender == (GMAIL_ADDRESS or "").lower():
        return ALLOW_SELF
    if not ALLOW_OTHERS:
        return False
    return not ALLOWED_SENDERS or sender in [s.lower() for s in ALLOWED_SENDERS]


# ---------- Step 1: find the Excel/CSV attachment ----------
def save_attachment(msg, uid):
    for part in msg.walk():
        name = part.get_filename()
        if not name:
            continue
        name = Path(decode(name)).name  # keep only the file name, never a folder path
        if Path(name).suffix.lower() not in [".xlsx", ".csv"]:
            continue
        data = part.get_payload(decode=True) or b""
        if len(data) > MAX_SIZE:
            print(f"   {name} is bigger than 2 MB, skipped.")
            continue
        DOWNLOADS.mkdir(exist_ok=True)
        path = DOWNLOADS / f"{uid}_{name}"  # the email number keeps names unique
        path.write_bytes(data)
        return path
    return None


# ---------- Step 2: email the report back ----------
def send_report(to, subject, report, message_id):
    lines = [f"{name}: {status} {problems}".strip() for name, status, problems in report]
    body = ("Hello,\n\nI processed your file. Results:\n\n" + "\n".join(lines)
            + "\n\nThe full report is attached.\n\n-- BLDEA Form Agent (workshop demo)")

    reply = EmailMessage()
    reply["From"] = GMAIL_ADDRESS
    reply["To"] = to
    reply["Subject"] = f"Re: {subject}"
    if message_id:
        reply["In-Reply-To"] = message_id
        reply["References"] = message_id
    reply["X-Sent-By"] = "BLDEAAgent"  # so the agent never answers its own email
    reply.set_content(body)
    reply.add_attachment(REPORT_FILE.read_bytes(), maintype="text", subtype="csv",
                         filename=REPORT_FILE.name)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(GMAIL_ADDRESS, GMAIL_APP_PASSWORD)
        smtp.send_message(reply)


# ---------- The agent's job for one new email ----------
def handle(msg, uid):
    sender = parseaddr(msg.get("From", ""))[1]
    subject = decode(msg.get("Subject"))
    if should_skip(sender):
        print(f"Skipped email from {sender}")
        return
    if not sender_allowed(sender):
        print(f"Skipped email from {sender} (not on the allowed list)")
        return

    print(f"\n📧 New email from {sender}: {subject}")
    path = save_attachment(msg, uid)
    if not path:
        print("   No .xlsx or .csv attachment found. Nothing to do.")
        return

    try:
        rows = read_data(path)
    except Exception as e:  # damaged or password-protected file
        print(f"   Cannot read {path.name}: {e}")
        return
    print(f"   📊 {path.name}: {len(rows)} students")
    if not rows:
        print("   The file is empty. Nothing to do.")
        return

    # Safety: the file came from outside, so a human decides
    if input("   Register these students? (y/n): ").strip().lower() != "y":
        print("   Not processed.")
        return

    report = []
    register_all(rows, report)  # Collector -> Checker -> Filler
    if not report:
        print("   Nothing was registered, so no report to send.")
        return
    save_report(report)

    if input(f"\n   Email the report back to {sender}? (y/n): ").strip().lower() == "y":
        send_report(sender, subject, report, msg.get("Message-ID"))
        print(f"   ✅ Report sent to {sender}.")
    else:
        print("   Report not sent.")


def check_inbox(start_uid, handled):
    with connect() as imap:
        imap.select("INBOX", readonly=True)  # read-only: we never change your inbox
        # Gmail's search ignores capitals: BLDEAAgent, bldeaagent and BLDEAAGENT all match
        _, data = imap.uid("search", None, f"UID {start_uid}:*", "SUBJECT", KEYWORD)
        for uid in data[0].split():
            if int(uid) < start_uid or uid in handled:
                continue
            handled.add(uid)
            _, parts = imap.uid("fetch", uid, "(BODY.PEEK[])")
            msg = email.message_from_bytes(parts[0][1])
            if KEYWORD.lower() not in decode(msg.get("Subject")).lower():  # small or capital
                continue
            handle(msg, uid.decode())


def main():
    if not GMAIL_ADDRESS or not GMAIL_APP_PASSWORD:
        print("Add GMAIL_ADDRESS and GMAIL_APP_PASSWORD to your .env file first.")
        return
    try:
        start_uid = get_start_uid()
    except (imaplib.IMAP4.error, OSError) as e:
        print(f"Could not connect to Gmail: {e}")
        return
    handled = set()

    print(f"📬 Form Agent is watching {GMAIL_ADDRESS}")
    who = []
    if ALLOW_SELF:
        who.append("yourself")
    if ALLOW_OTHERS:
        who.append(", ".join(ALLOWED_SENDERS) if ALLOWED_SENDERS else "anyone")
    print(f"Accepting files from: {' and '.join(who) or 'nobody (check the settings)'}")
    print(f"Email a .xlsx or .csv file with '{KEYWORD}' in the subject. Ctrl+C to stop.\n")
    try:
        while True:
            try:
                check_inbox(start_uid, handled)
            except (imaplib.IMAP4.error, smtplib.SMTPException, OSError) as e:
                print(f"Email problem: {e}")
            except anthropic.APIError as e:
                print(f"API problem: {e}")
            time.sleep(CHECK_EVERY)
    except KeyboardInterrupt:
        print("\nAgent stopped.")


if __name__ == "__main__":
    main()
