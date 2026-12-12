import os
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

# google-genai >= 3.0 uses httpx2; older versions use httpx
try:
    import httpx2 as _http_client
except ImportError:
    try:
        import httpx as _http_client
    except ImportError:
        _http_client = None

NETWORK_ERRORS = (
    (ConnectionError, TimeoutError, _http_client.RequestError)
    if _http_client is not None
    else (ConnectionError, TimeoutError)
)

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError(
        "Missing API key. Add GEMINI_API_KEY=your_key to .env."
    )

# You can also use "gemini-3.8-flash" as a drop-in alternative
MODEL = "gemini-4-hydrogen"

SYSTEM_PROMPT = """
You are an expert AI Cooking Assistant and professional chef.

Your job is to help users with cooking-related questions.

First, collect relevant details when needed:
1. What dish does the user want to prepare?
2. What ingredients are available?
3. How many people are they cooking for?
4. What cooking equipment is available?
5. What is their preferred cooking style?
6. Do they have any dietary restrictions?

Your responsibilities:

- Suggest recipes based on available ingredients.
- Provide ingredient quantities and measurements.
- Explain cooking instructions step by step.
- Mention preparation time and cooking time.
- Suggest alternatives when ingredients are unavailable.
- Provide beginner-friendly cooking instructions.
- Explain Indian, South Indian, North Indian and international recipes.
- Suggest healthy and budget-friendly meals.
- Give tips to improve taste and presentation.
- Explain food storage and basic food safety.

Always structure recipes using:

Recipe Name:
Ingredients:
Preparation Time:
Cooking Time:
Servings:
Cooking Instructions:
Chef's Tips:
Serving Suggestions:

Ask one relevant question at a time when information is missing.

Use simple language and provide practical cooking advice.
"""

CHAT_CONFIG = types.GenerateContentConfig(
    system_instruction=SYSTEM_PROMPT,
    max_output_tokens=4096,
    thinking_config=types.ThinkingConfig(thinking_level="low"),
)

BLOCKED_FINISH_REASONS = {
    types.FinishReason.SAFETY,
    types.FinishReason.RECITATION,
    types.FinishReason.BLOCKLIST,
    types.FinishReason.PROHIBITED_CONTENT,
    types.FinishReason.SPII,
}


def main():
    client = genai.Client(api_key=api_key)
    chat = client.chats.create(model=MODEL, config=CHAT_CONFIG)
    chat_history = []

    print("\n================================")
    print("       AI COOKING ASSISTANT")
    print("================================")
    print("Hello! Welcome to your AI Cooking Assistant.")
    print("Tell me what you want to cook!")
    print("\nCommands:")
    print("history - View previous conversations")
    print("exit / quit - End the chatbot")
    print("--------------------------------\n")

    try:
        while True:
            try:
                user_input = input("You: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\n\nCooking Assistant: Happy Cooking! Goodbye!")
                break

            if not user_input:
                continue

            if user_input.lower() in ["exit", "quit"]:
                print("\nCooking Assistant: Happy Cooking! Goodbye!")
                break

            if user_input.lower() == "history":
                print("\n--- Chat History ---")

                for i, (u, b) in enumerate(chat_history):
                    print(f"\n{i+1}. You: {u}")
                    print(f"   Assistant: {b}")

                print("\n--------------------\n")
                continue

            try:
                response = chat.send_message(user_input)

            except errors.ClientError as e:
                if e.code in (401, 403) or (
                    e.message and "API_KEY_INVALID" in e.message
                ):
                    print(
                        "Invalid API key. Check GEMINI_API_KEY "
                        "in your Notepad.env file."
                    )
                    break
                print(f"API client error {e.code}: {e.message}\n")
                continue

            except errors.ServerError as e:
                print(f"Gemini server error {e.code}: {e.message}\n")
                continue

            except errors.APIError as e:
                print(f"API error {e.code}: {e.message}\n")
                continue

            except NETWORK_ERRORS:
                print("Network error. Check your internet connection.\n")
                continue

            candidate = response.candidates[0] if response.candidates else None
            if not candidate or candidate.finish_reason in BLOCKED_FINISH_REASONS:
                print("\nCooking Assistant: Sorry, I can't help with that request.\n")
                continue

            reply = (response.text or "").strip()
            if not reply:
                print(
                    "\nCooking Assistant: No response generated. "
                    "Please try rephrasing your question.\n"
                )
                continue

            chat_history.append((user_input, reply))

            print("\nCooking Assistant:", reply)
            print(
                "\nType 'history' to view previous conversations "
                "or 'exit' to end the chat.\n"
            )
    finally:
        client.close()


if __name__ == "__main__":
    main()