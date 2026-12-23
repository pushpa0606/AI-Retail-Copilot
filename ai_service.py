"""Gemini API integration with graceful fallback when API key is unavailable."""

from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv

load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_api_key_here",
    "changeme",
    "none",
}


def get_api_key() -> str:
    """Read GEMINI_API_KEY from environment (after loading .env)."""
    load_dotenv(override=False)
    return os.getenv("GEMINI_API_KEY", "").strip()


def get_model_name() -> str:
    """Read optional GEMINI_MODEL from environment."""
    load_dotenv(override=False)
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL


def get_ai_status() -> dict[str, Any]:
    """Check whether the Gemini SDK and API key are ready without raising errors."""
    api_key = get_api_key()
    model = get_model_name()

    try:
        from google import genai  # noqa: F401
        sdk_installed = True
    except Exception:
        sdk_installed = False

    if not sdk_installed:
        return {
            "available": False,
            "sdk_installed": False,
            "model": model,
            "reason": "The 'google-genai' package is not installed. Run: pip install -r requirements.txt",
        }

    if api_key.lower() in _PLACEHOLDER_KEYS:
        return {
            "available": False,
            "sdk_installed": True,
            "model": model,
            "reason": "GEMINI_API_KEY is missing or still set to a placeholder in your environment / .env file.",
        }

    return {
        "available": True,
        "sdk_installed": True,
        "model": model,
        "reason": f"Connected configuration found (model: {model}).",
    }


def _call_gemini(prompt: str, system_instruction: str) -> tuple[bool, str]:
    """Call Gemini using the official google-genai SDK with safe error handling."""
    status = get_ai_status()
    if not status["available"]:
        return False, f"AI Unavailable: {status['reason']}"

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=get_api_key())
        response = client.models.generate_content(
            model=status["model"],
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.2,
            ),
        )
        text = getattr(response, "text", None)
        if not text or not str(text).strip():
            return False, "Gemini returned an empty response. Please try again."
        return True, str(text).strip()
    except Exception as exc:
        return (
            False,
            f"AI request failed ({type(exc).__name__}): {exc}. "
            "Check your GEMINI_API_KEY, GEMINI_MODEL, quota, or internet connection.",
        )


def generate_business_advice(context: dict[str, Any]) -> tuple[bool, str]:
    """Ask Gemini to explain retail recommendations strictly from calculated metrics."""
    system_instruction = (
        "You are an honest, practical AI Retail Copilot advising a small retail store owner in India. "
        "Currency is INR (₹). Base EVERY number, product name, and claim strictly on the JSON metrics provided. "
        "Never invent sales, costs, forecasts, or external market trends. "
        "Clearly label projections or reorder suggestions as estimates. "
        "If the JSON indicates sample data is included, include one brief reminder that insights reflect sample/demo data."
    )

    prompt = (
        "Analyze the calculated retail business metrics below and give clear, structured business recommendations.\n\n"
        "Use these exact sections:\n"
        "1. **Executive Snapshot** (3 concise bullets citing exact KPI numbers)\n"
        "2. **Urgent Inventory Actions** (focus on Out of Stock and Low Stock items, with estimated reorder suggestions)\n"
        "3. **Sales & Revenue Opportunities** (top performers, category concentration, and zero-sales/slow-moving items)\n"
        "4. **3-Step Action Plan for This Week**\n\n"
        "Keep the tone crisp, beginner-friendly, and interview-ready. Do not fabricate missing data.\n\n"
        f"METRICS_JSON:\n{json.dumps(context, indent=2)}"
    )
    return _call_gemini(prompt, system_instruction)


def ask_business_data(question: str, context: dict[str, Any]) -> tuple[bool, str]:
    """Answer a natural-language business question strictly using app data."""
    q_clean = str(question).strip()
    if not q_clean:
        return False, "Please enter a question about your sales or inventory data."

    system_instruction = (
        "You are a strictly grounded data analyst assistant for a retail store app. "
        "Currency is INR (₹). Answer the user's question ONLY using facts present in DATA_JSON. "
        "Cite exact numbers, product names, SKUs, and date ranges whenever possible. "
        "CRITICAL RULE: If the provided data does NOT contain what is needed to answer the question "
        "(for example: marketing spend, customer phone/email, competitor prices, footfall, returns/refunds, "
        "tax/GST, exact supplier delivery times, or guaranteed future sales), DO NOT guess or invent anything. "
        "Instead, explicitly start your answer with: "
        "'Insufficient data:' and briefly explain what data is missing from the app. "
        "Keep answers concise, clear, and well-structured."
    )

    prompt = (
        f"USER_QUESTION:\n{q_clean}\n\n"
        f"DATA_JSON:\n{json.dumps(context, indent=2)}"
    )
    return _call_gemini(prompt, system_instruction)

