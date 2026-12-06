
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


# Extract category from model response
def extract_category(response):
    response = response.strip().lower()

    for category in categories:
        if response == category.lower():
            return category

    # Handle responses such as "Category: Billing"
    for category in categories:
        if f"category: {category.lower()}" in response:
            return category

    return "Unrecognized"


# Call Groq API
def get_prediction(prompt):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=TEMPERATURE,
        max_completion_tokens=100
    )

    return response.choices[0].message.content.strip()


# Zero-Shot prompt
def zero_shot_prompt(message):
    return f"""
You are a customer support ticket classifier.

Choose exactly one category from:
{", ".join(categories)}

Return only the category name.

Ticket: {message}
"""


# Few-Shot prompt
def few_shot_prompt(message):
    return f"""
You are a customer support ticket classifier.

Choose exactly one category from:
{", ".join(categories)}

Examples:

Ticket: I cannot access my account after forgetting my password.
Category: Account Access

Ticket: My subscription payment was charged twice.
Category: Billing

Ticket: The application crashes when I open it.
Category: Technical Issue

Ticket: I received a damaged product and need my money back.
Category: Refund

Ticket: My package has not arrived on time.
Category: Delivery

Classify this new ticket.

Ticket: {message}

Return only the category name.
"""


# Run classification
zero_score = 0
few_score = 0

print("\nCUSTOMER SUPPORT TICKET CLASSIFICATION")
print("=" * 55)
print("Model:", MODEL)
print("Temperature:", TEMPERATURE)

for ticket in tickets:

    ticket_id = ticket["id"]
    message = ticket["message"]
    expected = ticket["expected_category"]

    zero_response = get_prediction(
        zero_shot_prompt(message)
    )

    few_response = get_prediction(
        few_shot_prompt(message)
    )

    zero_category = extract_category(zero_response)
    few_category = extract_category(few_response)

    zero_correct = zero_category == expected
    few_correct = few_category == expected

    if zero_correct:
        zero_score += 1

    if few_correct:
        few_score += 1

    print("\n" + "-" * 55)
    print("Ticket ID:", ticket_id)
    print("Expected Category:", expected)

    print(
        "Zero-Shot Prediction:",
        zero_category,
        "|",
        "Correct" if zero_correct else "Incorrect"
    )

    print(
        "Few-Shot Prediction:",
        few_category,
        "|",
        "Correct" if few_correct else "Incorrect"
    )


# Final comparison scores
print("\n" + "=" * 55)
print("FINAL COMPARISON RESULTS")
print("=" * 55)

print(f"Zero-Shot Score: {zero_score}/5")
print(f"Zero-Shot Accuracy: {zero_score * 20}%")

print(f"Few-Shot Score: {few_score}/5")
print(f"Few-Shot Accuracy: {few_score * 20}%")

if few_score > zero_score:
    print("Better Performance: Few-Shot")
elif zero_score > few_score:
    print("Better Performance: Zero-Shot")
else:
    print("Both methods achieved the same score.")
