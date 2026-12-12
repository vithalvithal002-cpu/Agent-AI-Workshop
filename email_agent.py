import os
import smtplib
from email.message import EmailMessage

import anthropic
from dotenv import load_dotenv

load_dotenv()  # reads ANTHROPIC_API_KEY, GMAIL_ADDRESS, GMAIL_APP_PASSWORD from .env

GMAIL_ADDRESS = os.getenv("GMAIL_ADDRESS")
GMAIL_APP_PASSWORD = os.getenv("GMAIL_APP_PASSWORD")

client = anthropic.Anthropic()
#MODEL = "claude-opus-5-5"
MODEL = "claude-haiku-5-5"

SYSTEM_PROMPT = (
    "You are an email assistant agent. When the user asks you to send an email, "
    "write a clear subject and a short, polite body, then call the send_email tool. "
    "If the recipient's email address is missing, ask for it. Never invent an address. "
    "After the tool runs, tell the user the result in one sentence."
)

# The tool the agent can use. Claude decides when to call it.
TOOLS = [
    {
        "name": "send_email",
        "description": "Send a plain-text email from the user's Gmail account. "
                       "The user is asked to approve every email before it is sent.",
        "input_schema": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient email address"},
                "subject": {"type": "string", "description": "Email subject line"},
                "body": {"type": "string", "description": "Plain-text email body"},
            },
            "required": ["to", "subject", "body"],
            "additionalProperties": False,
        },
        "strict": True,
    }
]


def send_email(to, subject, body):
    """The tool itself: show the email, ask for approval, then send it via Gmail."""
    print("\n------ Email preview ------")
    print(f"To:      {to}")
    print(f"Subject: {subject}\n")
    print(body)
    print("---------------------------")
    if input("Send this email? (y/n): ").strip().lower() != "y":
        return "The user cancelled. The email was not sent."

    msg = EmailMessage()
    msg["From"] = GMAIL_ADDRESS
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(body)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(GMAIL_ADDRESS, GMAIL_APP_PASSWORD)
        smtp.send_message(msg)
    return f"Email sent to {to}."


def run_agent(messages):
    """Agent loop: ask Claude, run any tool it calls, repeat until it answers."""
    while True:
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
            # If a safety check declines a request, retry it on a fallback model
            # betas=["server-side-fallback-2026-07-01"],
            # fallbacks="default",
        )
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "refusal":
            return "Sorry, I can't help with that request."
        if response.stop_reason != "tool_use":
            return "".join(b.text for b in response.content if b.type == "text")

        results = []
        for block in response.content:
            if block.type == "tool_use" and block.name == "send_email":
                try:
                    output, failed = send_email(**block.input), False
                except Exception as e:  # e.g. wrong app password, no internet
                    output, failed = f"Sending failed: {e}", True
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": output,
                    "is_error": failed,
                })
        messages.append({"role": "user", "content": results})


def main():
    if not GMAIL_ADDRESS or not GMAIL_APP_PASSWORD:
        print("Add GMAIL_ADDRESS and GMAIL_APP_PASSWORD to your .env file first.")
        return

    print("Email Agent ready. Example: 'Send a mail to friend@gmail.com saying the workshop is at 10 AM tomorrow'")
    print("Type 'exit' to stop.\n")
    conversation = []

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        start = len(conversation)
        conversation.append({"role": "user", "content": user_input})
        try:
            reply = run_agent(conversation)
        except anthropic.AuthenticationError:
            print("Invalid API key. Check ANTHROPIC_API_KEY in your .env file.")
            break
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
            print(f"API problem: {e}\n")
            del conversation[start:]  # forget the failed turn
            continue

        print("\nAgent:", reply, "\n")


if __name__ == "__main__":
    main()
