
# Day-02 Assignment – Customer Support Ticket Classifier

## Objective

To build and test a customer support ticket classifier using the Groq API and Python.

The assignment focuses on Zero-Shot prompting, Few-Shot prompting, classification accuracy and JSON response validation.

## 1. Test Tickets

Five fictional customer support tickets were created and assigned reference labels before running the model.

The categories used were:

1. Account Access
2. Billing
3. Technical Issue
4. Refund
5. Delivery

The ticket IDs, messages and expected categories are stored in `tickets.json`.

## 2. Zero-Shot Prompt

The model was given classification instructions and the available categories without any examples.

**Prompt:**

```text
You are a customer support ticket classifier.

Choose exactly one category from the given categories.

Return only the category name.

Ticket: [Customer ticket message]
```

## 3. Few-Shot Prompt

The model was given example tickets with their corresponding categories before classifying the new ticket.

**Prompt:**

```text
You are a customer support ticket classifier.

Choose exactly one category from the given categories.

Examples:

Ticket: I cannot access my account.
Category: Account Access

Ticket: My subscription was charged twice.
Category: Billing

Ticket: The application crashes.
Category: Technical Issue

Ticket: I received a damaged product.
Category: Refund

Ticket: My package has not arrived.
Category: Delivery

Classify the new ticket and return only the category name.
```

## 4. Prompt Comparison Results

Both prompts were tested using the same five tickets, Groq model and temperature setting.

| Prompting Method | Correct Predictions | Accuracy |
|---|---:|---:|
| Zero-Shot | [Enter score]/5 | [Enter percentage]% |
| Few-Shot | [Enter score]/5 | [Enter percentage]% |

## 5. JSON Classification

One classification prompt was used to request structured JSON responses for all five tickets.

The JSON response contains:

- `ticket_id`
- `category`
- `reason`

The responses were checked for valid JSON syntax, required fields and valid category values.

### JSON Validation Result

Valid JSON Responses: [Enter actual score]/5

JSON Validity: [Enter actual percentage]%

## 6. Limitation

The model may sometimes predict an incorrect category for a customer support ticket.

For example, a delivery-related ticket may be classified as a Technical Issue.

Therefore, LLM-based classification is not always perfectly accurate and requires evaluation against reference labels.

## 7. Technologies Used

- Python
- Groq API
- Large Language Models (LLMs)
- Prompt Engineering
- JSON

## Conclusion

This assignment provided practical experience in classifying customer support tickets using Zero-Shot and Few-Shot prompting.

It also helped in understanding structured JSON responses, validating model outputs and evaluating classification accuracy.
