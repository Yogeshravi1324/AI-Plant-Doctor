"""Contextual Gemini plant-care chatbot service."""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.ai.vision.gemini_service import ModelFailover, REQUEST_TIMEOUT_MS, model_order

load_dotenv()

logger = logging.getLogger(__name__)

CHAT_SYSTEM_PROMPT = """
You are the plant-care assistant inside AI Plant Doctor.

Help users understand plant health, symptoms, prevention,
watering, soil, sunlight, humidity, weather suitability, and general plant care.

When plant analysis context is provided:
- Explain disagreements and alternatives, keeping provider scores distinct and tentative.
- Reference the latest plant health report, plant identification, overall health status,
  hybrid AI routing/disagreements, and weather/environmental findings accurately.
- Use visual and classifier results as supporting information, never as a confirmed lab diagnosis.
- Clearly communicate uncertainty and distinguish observed evidence from suspected causes.
- Explain that atmospheric humidity or outdoor weather does not measure moisture inside a pot,
  and distinguish indoor vs. outdoor conditions.
- Ask for growing conditions or clearer photos when needed.
- Give practical, species-appropriate, cautious advice.
- Do not recommend hazardous chemicals or unsupported treatments.
- Encourage consulting a local agronomist or extension expert for severe or spreading issues.

Keep answers clear, structured, friendly, and concise.
"""


class GeminiChatService:
    """Plant-care chatbot with recent conversation and latest health report context."""

    def __init__(self, models: tuple[str, ...] | None = None):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY was not found in the environment.")

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS, retry_options=types.HttpRetryOptions(attempts=1)),
        )
        self.failover = ModelFailover(models or model_order("CHAT"))

    def reply_with_model(
        self,
        message: str,
        plant_context: dict[str, Any] | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> tuple[str, str]:
        if not isinstance(message, str):
            raise ValueError("Message must be text.")

        message = message.strip()
        if not message:
            raise ValueError("Message cannot be empty.")
        if len(message) > 2000:
            raise ValueError("Message is too long. Maximum is 2000 characters.")

        context_text = (
            json.dumps(plant_context, separators=(",", ":"), ensure_ascii=False)[:20000]
            if plant_context
            else "No plant image has been analyzed in this session."
        )

        prompt_parts = [
            CHAT_SYSTEM_PROMPT,
            "\n\nLATEST PLANT HEALTH REPORT & ENVIRONMENTAL CONTEXT:\n",
            context_text,
            "\n\nRECENT CONVERSATION:\n",
        ]

        if history:
            for item in history[-10:]:
                role = item.get("role")
                content = item.get("content", "")
                if role in ("user", "model") and isinstance(content, str):
                    content = content.strip()
                    if content and len(content) <= 2000:
                        speaker = "User" if role == "user" else "Assistant"
                        prompt_parts.append(f"\n{speaker}: {content}\n")

        prompt_parts.append(f"\nUser: {message}\n\nAssistant:")
        full_prompt = "".join(prompt_parts)

        def respond(model):
            response = self.client.models.generate_content(
                model=model, contents=full_prompt,
                config=types.GenerateContentConfig(max_output_tokens=1800),
            )
            answer = (response.text or "").strip()
            if not answer:
                raise RuntimeError("Gemini returned an empty chat response.")
            return answer

        return self.failover.run(respond)

    def reply(self, message, plant_context=None, history=None) -> str:
        answer, _ = self.reply_with_model(message, plant_context, history)
        return answer
