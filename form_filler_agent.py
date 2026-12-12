import json
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from playwright.sync_api import sync_playwright

load_dotenv()  # reads ANTHROPIC_API_KEY from the .env file

MODEL = "claude-haiku-5-5"
FORM_FILE = Path(__file__).parent / "registration_form.html"  # our own demo form

client = anthropic.Anthropic()

# JavaScript that runs inside the page: it lists every field the form has
READ_FIELDS_JS = """
() => {
  const fields = {};
  for (const el of document.querySelectorAll("input[name], select[name], textarea[name]")) {
    const name = el.name;
    if (fields[name]) {                       // extra radio button of the same group
      fields[name].options.push(el.value);
      continue;
    }
    const label = document.querySelector(`label[for="${el.id}"]`);
    fields[name] = {
      name: name,
      label: el.type === "radio" ? name : (label ? label.innerText : name),
      kind: el.tagName === "SELECT" ? "select" : el.type,
      options: el.tagName === "SELECT"
        ? [...el.options].map(o => o.value).filter(v => v)
        : (el.type === "radio" ? [el.value] : []),
    };
  }
  return Object.values(fields);
}
"""


# ---------- Step 1: the agent LOOKS at the form ----------
def read_form(page):
    return page.evaluate(READ_FIELDS_JS)


# ---------- Step 2: the agent THINKS (Claude matches the info to the fields) ----------
def build_schema(fields):
    properties = {}
    for field in fields:
        if field["options"]:
            # Dropdowns and radio buttons: Claude may only pick a real option ("" = unknown)
            properties[field["name"]] = {"type": "string", "enum": field["options"] + [""]}
        else:
            properties[field["name"]] = {"type": "string", "description": field["label"]}
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def plan_answers(fields, student_info):
    field_list = "\n".join(f"- {f['name']}: {f['label']} ({f['kind']})" for f in fields)
    response = client.messages.create(
        model=MODEL,
        max_tokens=2000,
        system="You fill in forms. Use only facts from the student's text. "
               "Use an empty string for anything not mentioned. Never invent details.",
        messages=[{
            "role": "user",
            "content": f"Form fields:\n{field_list}\n\nStudent's text:\n<info>\n{student_info}\n</info>",
        }],
        output_config={
            "effort": "low",
            "format": {"type": "json_schema", "schema": build_schema(fields)},
        },
    )
    if response.stop_reason == "refusal":
        return None
    return json.loads("".join(b.text for b in response.content if b.type == "text"))


# ---------- Step 3: the agent ACTS (types into the real browser) ----------
def fill_form(page, fields, answers):
    for field in fields:
        value = answers.get(field["name"], "")
        if not value:
            print(f"  - {field['label']}: (not given, left empty)")
            continue
        print(f"  - {field['label']}: {value}")

        if field["kind"] == "radio":
            page.check(f"input[name='{field['name']}'][value='{value}']")
        elif field["kind"] == "select":
            page.select_option(f"[name='{field['name']}']", value)
        else:
            box = page.locator(f"[name='{field['name']}']")
            box.click()
            box.press_sequentially(value, delay=40)  # types slowly so students can watch


def read_student_info():
    print("Paste the student's details in any style. Type END on a new line when finished:")
    lines = []
    while True:
        line = input()
        if line.strip().upper() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def main():
    print("=== Form Filler Agent ===")
    print("Example: hi im Ravi Kumar, 3rd yr CSE, usn 2BL22CS045, ravi@example.com,")
    print("         98450 12345, veg, team ByteBusters, idea: app that finds free classrooms\n")

    student_info = read_student_info()
    if not student_info:
        print("Nothing entered. Bye!")
        return

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False, slow_mo=150)  # visible browser
        page = browser.new_page()
        page.goto(FORM_FILE.as_uri())

        print("\n👀 Reading the form...")
        fields = read_form(page)
        print(f"   Found {len(fields)} fields: {', '.join(f['name'] for f in fields)}")

        print("\n🧠 Asking Claude to match your details to the fields...")
        try:
            answers = plan_answers(fields, student_info)
        except anthropic.AuthenticationError:
            print("Invalid API key. Check ANTHROPIC_API_KEY in your .env file.")
            browser.close()
            return
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
            print(f"API problem: {e}")
            browser.close()
            return
        if answers is None:
            print("Claude declined this request.")
            browser.close()
            return

        print("\n✍️  Filling the form:")
        fill_form(page, fields, answers)

        # Safety: a human checks the form before anything is submitted
        choice = input("\nCheck the browser. Submit the form? (y/n): ").strip().lower()
        if choice == "y":
            page.click("button[type=submit]")
            print("✅ Submitted (demo form: nothing leaves your computer).")
        else:
            print("❌ Not submitted.")

        input("Press Enter to close the browser...")
        browser.close()


if __name__ == "__main__":
    main()
