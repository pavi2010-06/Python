
import os
import json
from pathlib import Path
from groq import Groq

# Groq API setup
api_key = os.environ.get("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is not set in PowerShell.")

client = Groq(api_key=api_key)

MODEL = "openai/gpt-oss-120b"
TEMPERATURE = 0

# Load tickets
BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "tickets.json", "r", encoding="utf-8") as file:
    data = json.load(file)

tickets = data["tickets"]
categories = data["categories"]

valid_count = 0

print("\nCUSTOMER SUPPORT TICKET - JSON CLASSIFICATION")
print("=" * 55)
print("Model:", MODEL)
print("Temperature:", TEMPERATURE)

# Process all five tickets
for ticket in tickets:

    ticket_id = ticket["id"]
    message = ticket["message"]

    prompt = f"""
You are a customer support ticket classifier.

Classify this ticket into exactly one category:
{", ".join(categories)}

Return only a valid JSON object with these fields:
ticket_id, category, reason

Use this format:
{{
    "ticket_id": "{ticket_id}",
    "category": "Billing",
    "reason": "The ticket is about a payment issue."
}}

Ticket ID: {ticket_id}
Ticket Message: {message}
"""

    print("\n" + "-" * 55)
    print("Ticket ID:", ticket_id)

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=TEMPERATURE,
            response_format={"type": "json_object"}
        )

        output = response.choices[0].message.content.strip()
        result = json.loads(output)

        # Validate JSON structure and required values
        required_fields = {"ticket_id", "category", "reason"}

        is_valid = (
            isinstance(result, dict)
            and required_fields.issubset(result.keys())
            and result["ticket_id"] == ticket_id
            and result["category"] in categories
            and isinstance(result["reason"], str)
            and bool(result["reason"].strip())
        )

        print("Model Response:")
        print(json.dumps(result, indent=4))

        if is_valid:
            valid_count += 1
            print("JSON Status: Valid")
        else:
            print("JSON Status: Invalid")

    except json.JSONDecodeError:
        print("JSON Status: Invalid")
        print("Reason: Invalid JSON syntax.")

    except Exception as error:
        print("Error:", error)
        print("JSON Status: Not Completed")


# Final validation score
print("\n" + "=" * 55)
print("FINAL JSON VALIDATION RESULTS")
print("=" * 55)

print(f"Valid JSON Responses: {valid_count}/5")
print(f"JSON Validity: {valid_count * 20}%")
