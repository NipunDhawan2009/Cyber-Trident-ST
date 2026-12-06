import json
import logging
from typing import Dict, Any
import ollama
from ollama import Client
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

# Pydantic schema for Ollama Structured Output
class SecurityEvaluation(BaseModel):
    threat_detected: bool
    threat_types: list[str]
    analysis: str
    recommended_action: str

SYSTEM_PROMPT = """You are an elite Cybersecurity Auditor and Threat Analyst specializing in communications involving Government Officials.
Your objective is to analyze the provided transcription of a conversation and identify ANY of the following:
1. Sensitive Data Leaks (Classified info, PII, passwords, secure locations, internal codes)
2. Social Engineering Techniques (Phishing, pretexting, urgency manipulation, authority spoofing, elicitation)
3. Any suspicious or malicious data exchange.

Analyze the transcript thoroughly. Return your findings strictly adhering to the requested JSON schema with keys:
- "threat_detected" (boolean)
- "threat_types" (array of strings)
- "analysis" (string)
- "recommended_action" (string)
"""

class LLMAnalyzer:
    def __init__(self, model_name: str = "qwen3.5:9b"):
        self.model_name = model_name
        self.client = Client(host='http://localhost:11434')

    def is_ollama_running(self) -> bool:
        """Check if Ollama server is reachable."""
        try:
            # We can check if list() succeeds
            self.client.list()
            return True
        except Exception:
            return False

    def get_available_models(self) -> list:
        """Get list of models installed in local Ollama."""
        try:
            response = self.client.list()
            return [model.model for model in response.models]
        except Exception:
            return []

    def analyze_transcript(self, transcript_text: str, provider: str = "local") -> Dict[str, Any]:
        """Analyze transcript for security threats using the selected backend provider."""
        if not transcript_text or not transcript_text.strip():
            return {
                "threat_detected": False,
                "threat_types": [],
                "analysis": "No transcript text provided.",
                "recommended_action": "None"
            }

        if provider == "hackclub":
            from core.hackclub_client import call_hackclub_chat
            return call_hackclub_chat(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": transcript_text},
                ],
                temperature=0.1,
            )

        if not self.is_ollama_running():
            return {
                "error": "Ollama is not running. Please start the Ollama application."
            }

        available_models = self.get_available_models()
        target_model = self.model_name
        
        if target_model not in available_models:
            qwen_models = [m for m in available_models if "qwen" in m.lower()]
            if qwen_models:
                target_model = qwen_models[0]
            else:
                return {
                    "error": f"Model '{self.model_name}' not found locally. Please run: ollama run {self.model_name}"
                }

        try:
            # Use official Ollama Python client with format=Schema
            response = self.client.chat(
                model=target_model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": transcript_text}
                ],
                format=SecurityEvaluation.model_json_schema(),
                options={
                    "temperature": 0.1
                }
            )

            llm_text = response.message.content.strip()

            try:
                # Parse the validated JSON
                parsed_json = json.loads(llm_text)
                parsed_json["raw_response"] = llm_text
                return parsed_json
            except json.JSONDecodeError:
                # This should rarely happen with format=schema, but just in case
                logger.error(f"Failed to parse LLM JSON: {llm_text}")
                return {
                    "threat_detected": False,
                    "threat_types": ["Unknown (JSON Parsing Failed)"],
                    "analysis": "The LLM did not return a valid JSON format.",
                    "recommended_action": "Please manually review the raw output below.",
                    "raw_response": llm_text
                }
                
        except Exception as e:
            logger.error(f"Ollama API error: {e}")
            return {
                "error": f"Failed to communicate with Ollama: {str(e)}"
            }
