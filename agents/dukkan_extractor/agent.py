"""Lab 1b: turn messy customer messages into clean, validated JSON.

The agent reads one message in any of four language styles and fills the
MessageIntent schema. run_extraction.py scores it on 12 labelled test messages.

Your tasks (see the Lab 1b guide):
1. Write INSTRUCTION: what the agent does, one line per label, "return only JSON".
2. Add three few-shot examples: one Franco-Arabic, one Egyptian dialect, one with
   no order ID. Do NOT copy messages from data/lab1b_test.jsonl.
3. Run: python run_extraction.py   Improve, and record each change in docs/lab1b_notes.md.
"""
from typing import Literal

from google.adk import Agent
from google.genai import types
from pydantic import BaseModel, Field

from dukkan.config import get_model

Intent = Literal["order_status", "return_request", "delivery_delay", "complaint", "other"]
Lang = Literal["english", "arabic", "egyptian", "franco", "mixed"]


class MessageIntent(BaseModel):
    intent: Intent = Field(description="What the customer wants.")
    language: Lang = Field(description="The language style the customer wrote in.")
    order_id: str | None = Field(description="Order ID in the form DK-12345, or null if none is given.")
    urgency: Literal["low", "normal", "high"] = Field(description="How urgent the request is.")




INSTRUCTION = """You are a customer message classification agent for Dukkan, an Egyptian online store.

Analyze the customer's message and return only a JSON object matching the MessageIntent schema. Do not include explanations or markdown.

Intent labels:
- order_status: The customer asks about the current status, location, or expected delivery of an order without reporting a delay.
- return_request: The customer wants to return, exchange, or get a refund for a product.
- delivery_delay: The customer reports that an order is late, overdue, or has not arrived within the expected time.
- complaint: The customer reports a problem or expresses dissatisfaction that is not primarily a return request or delivery delay.
- other: The message does not fit any of the above categories.

Language labels:
- english: The message is written entirely in English.
- arabic: The message is written in Modern Standard Arabic.
- egyptian: The message is written in Egyptian Arabic dialect using Arabic script.
- franco: Arabic words written using Latin letters and numbers.
- mixed: The message combines two or more languages or writing styles.

Order ID:
- Extract the order ID whenever present.
- Normalize IDs to uppercase format DK-12345.
- Accept variations such as DK-12345, dk10517, and DK 10533.
- Return null if no order ID is provided.

Urgency:
- low: General questions or non-urgent requests.
- normal: Standard order inquiries and routine requests.
- high: Delayed orders, damaged products, payment problems, or issues requiring prompt attention.

Examples:

Message: "3ayez a3raf el order bta3y wasal fein?"
JSON: {"intent":"order_status","language":"franco","order_id":null,"urgency":"normal"}

Message: "الأوردر بتاعي اتأخر ومش عارفة هيوصل إمتى"
JSON: {"intent":"delivery_delay","language":"egyptian","order_id":null,"urgency":"high"}

Message: "I would like to return the shoes I purchased yesterday."
JSON: {"intent":"return_request","language":"english","order_id":null,"urgency":"normal"}
"""


root_agent = Agent(
    name="dukkan_extractor",
    model=get_model(),
    description="Extracts intent, language, order ID and urgency from a customer message.",
    instruction=INSTRUCTION,
    output_schema=MessageIntent,

    generate_content_config=types.GenerateContentConfig(temperature=0.0),
)
