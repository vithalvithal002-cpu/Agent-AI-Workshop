import json
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from playwright.sync_api import Error as PlaywrightError, sync_playwright

# Reuse the "look" and "act" parts from the single form-filler agent
from form_filler_agent import FORM_FILE, build_schema, fill_form, read_form

load_dotenv()  # reads ANTHROPIC_API_KEY from the .env file

DATA_FILE = Path(__file__).parent / "student_messages.txt"  # where the data comes from

client = anthropic.Anthropic()

# ---------- The team ----------
# Agent 1 COLLECTOR : reads messy messages and pulls out each student's details
# Agent 2 CHECKER   : checks every record for missing or wrong data
# Agent 3 FILLER    : types the good records into the browser form


def ask_claude(model, system, prompt, schema):
    response = client.messages.create(
        model=model,
        max_tokens=4000,
        system=system,
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
    )
    if response.stop_reason == "refusal":
        return None
    return json.loads("".join(b.text for b in response.content if b.type == "text"))


# ---------- Agent 1: COLLECTOR ----------
def collector_agent(messages_text, fields):
    print("\n📥 COLLECTOR agent: reading the messages...")
    schema = {
        "type": "object",
        "properties": {"students": {"type": "array", "items": build_schema(fields)}},
        "required": ["students"],
        "additionalProperties": False,
    }
    field_list = "\n".join(f"- {f['name']}: {f['label']}" for f in fields)
    result = ask_claude(
        model="claude-haiku-5-5",
        system="You collect registration details from messy messages. One record per student. "
               "Copy facts exactly. Use an empty string for anything missing. Never invent details.",
        prompt=f"Form fields:\n{field_list}\n\nMessages:\n<messages>\n{messages_text}\n</messages>",
        schema=schema,
    )
    students = result["students"] if result else []
    names = ", ".join(student.get("student_name") or "(no name)" for student in students)
    print(f"   Found {len(students)} students: {names}")
    return students


# ---------- Agent 2: CHECKER ----------
CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "ok": {"type": "boolean"},
        "problems": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["ok", "problems"],
    "additionalProperties": False,
}


def checker_agent(student):
    result = ask_claude(
        model="claude-sonnet-5-5",  # the careful reviewer gets the smarter model
        system="You check hackathon registrations. Rules: full name, USN, email and phone are required. "
               "USN looks like 2BL22CS045. Email must look complete (name@domain.com). "
               "Phone must have 10 digits. ok=false if any rule fails; list each problem briefly.",
        prompt=json.dumps(student),
        schema=CHECK_SCHEMA,
    )
    return result or {"ok": False, "problems": ["Checker declined to review this record."]}


# ---------- Agent 3: FILLER (runs in the browser) ----------
def filler_agent(page, fields, student):
    if page.is_closed():
        print("   Browser window is closed; this student cannot be filled or submitted.")
        return "browser closed"

    page.goto(FORM_FILE.as_uri())  # fresh, empty form for each student
    fill_form(page, fields, student)
    if page.is_closed():
        print("   Browser window closed while filling; this student was not submitted.")
        return "browser closed"

    choice = input("   Check the browser (leave it open). Submit this form? (y/n): ").strip().lower()
    if choice == "y":
        if page.is_closed():
            print("   Browser window is closed; this student was not submitted.")
            return "browser closed"
        try:
            page.click("button[type=submit]")
        except PlaywrightError:
            if page.is_closed():
                print("   Browser closed during submission; this student was not submitted.")
                return "browser closed"
            raise

        try:
            page.wait_for_timeout(1500)  # let students see the success message
        except PlaywrightError:
            if page.is_closed():
                return "submitted (browser closed afterward)"
            raise
        return "submitted"
    return "skipped by human"


def main():
    print("=== Multi-Agent Form Team: Collector → Checker → Filler ===")
    if not DATA_FILE.is_file():
        print(f"Student messages file not found: {DATA_FILE}")
        print("Create this file with the students' messages, then run the script again.")
        return

    messages_text = DATA_FILE.read_text(encoding="utf-8")
    report = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False, slow_mo=120)
        page = browser.new_page()
        page.goto(FORM_FILE.as_uri())
        fields = read_form(page)

        try:
            students = collector_agent(messages_text, fields)

            for student in students:
                name = student.get("student_name") or "(no name)"
                print(f"\n🔍 CHECKER agent: reviewing {name}...")
                check = checker_agent(student)

                if not check["ok"]:
                    print("   ❌ Problems found, NOT filling the form:")
                    for problem in check["problems"]:
                        print(f"      - {problem}")
                    report.append((name, "needs fixing: " + "; ".join(check["problems"])))
                    continue

                print("   ✅ Looks good.")
                print(f"✍️  FILLER agent: filling the form for {name}...")
                report.append((name, filler_agent(page, fields, student)))

        except anthropic.AuthenticationError:
            print("Invalid API key. Check ANTHROPIC_API_KEY in your .env file.")
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
            print(f"API problem: {e}")

        browser.close()

    print("\n📋 FINAL REPORT")
    for name, status in report:
        print(f"   {name:<20} {status}")


if __name__ == "__main__":
    main()
