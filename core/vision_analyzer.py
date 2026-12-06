import logging
import base64
import json
from io import BytesIO
from typing import Dict, Any, List
from PIL import Image

import easyocr
import ollama
from ollama import Client
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Pydantic schema for OCR-based threat analysis
class ChatSecurityEvaluation(BaseModel):
    threat_detected: bool
    threat_types: list[str]
    extracted_text_summary: str
    analysis: str
    recommended_action: str

VISION_SYSTEM_PROMPT = """You are an elite Cybersecurity Auditor and Threat Analyst specializing in communications involving Government Officials.
You are evaluating a screenshot of a chat conversation. You have been provided with both the raw image of the chat and the extracted text via OCR.

Your objective is to identify ANY of the following:
1. Sensitive Data Leaks (Classified info, PII, passwords, secure locations, internal codes, phone numbers, ID cards)
2. Social Engineering Techniques (Phishing links, pretexting, urgency manipulation, authority spoofing, elicitation, blackmail)
3. Any suspicious or malicious data exchange or unauthorized file sharing.

Analyze BOTH the text and the visual context of the image thoroughly.
Return your findings strictly as a JSON object with keys:
- "threat_detected" (boolean)
- "threat_types" (array of strings)
- "extracted_text_summary" (string)
- "analysis" (string)
- "recommended_action" (string)
"""

class VisionOCRAnalyzer:
    def __init__(self, vision_model: str = "qwen3.5:9b", lang: list = None):
        """
        Initialize the OCR engine and the Vision LLM client.
        """
        self.vision_model = vision_model
        self.lang = lang or ['en']
        self._reader = None
        self.client = Client(host='http://localhost:11434')

    @property
    def reader(self):
        if self._reader is None:
            # Lazy-load EasyOCR reader on first OCR call
            self._reader = easyocr.Reader(self.lang, gpu=False)
        return self._reader

    def is_ollama_running(self) -> bool:
        try:
            self.client.list()
            return True
        except Exception:
            return False

    def get_available_models(self) -> list:
        try:
            response = self.client.list()
            return [model.model for model in response.models]
        except Exception:
            return []

    def extract_text_from_image(self, image: Image.Image) -> str:
        """Run EasyOCR to extract all text from a PIL Image."""
        try:
            # EasyOCR expects a numpy array or file path. Convert PIL to numpy.
            import numpy as np
            img_array = np.array(image)
            
            # Read text (detail=0 returns just the strings)
            results = self.reader.readtext(img_array, detail=0)
            return "\n".join(results)
        except Exception as e:
            logger.error(f"OCR Error: {e}")
            return f"OCR Extraction Failed: {str(e)}"

    def analyze_chat_screenshot(self, image: Image.Image, provider: str = "local") -> Dict[str, Any]:
        """
        Extract text using OCR and pass both text and image to the selected Vision AI backend.
        """
        # 1. Run OCR
        ocr_text = self.extract_text_from_image(image)

        # 2. Convert PIL Image to Base64
        buffered = BytesIO()
        img_rgb = image.convert('RGB')
        img_rgb.save(buffered, format="JPEG", quality=90)
        img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

        prompt_text = f"Here is the text extracted via OCR:\n---\n{ocr_text}\n---\n\nPlease analyze both the image and the extracted text for security threats."

        if provider == "hackclub":
            from core.hackclub_client import call_hackclub_chat
            res = call_hackclub_chat(
                messages=[
                    {"role": "system", "content": VISION_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt_text},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                            },
                        ],
                    },
                ],
                temperature=0.1,
            )
            if "error" not in res:
                res["ocr_text"] = ocr_text
            return res

        if not self.is_ollama_running():
            return {"error": "Ollama is not running. Please start the Ollama application."}

        available_models = self.get_available_models()
        target_model = self.vision_model
        
        if target_model not in available_models:
            # Fallback to any qwen model if the exact version isn't available
            qwen_models = [m for m in available_models if "qwen" in m.lower()]
            if qwen_models:
                target_model = qwen_models[0]
            else:
                return {
                    "error": f"Model '{self.vision_model}' not found locally. Please run: ollama run {self.vision_model}"
                }

        try:
            # 3. Call Ollama with Vision
            response = self.client.chat(
                model=target_model,
                messages=[
                    {"role": "system", "content": VISION_SYSTEM_PROMPT},
                    {
                        "role": "user", 
                        "content": prompt_text,
                        "images": [img_b64]
                    }
                ],
                format=ChatSecurityEvaluation.model_json_schema(),
                options={
                    "temperature": 0.1
                }
            )

            llm_text = response.message.content.strip()

            try:
                parsed_json = json.loads(llm_text)
                parsed_json["raw_response"] = llm_text
                parsed_json["ocr_text"] = ocr_text
                return parsed_json
            except json.JSONDecodeError:
                return {
                    "threat_detected": False,
                    "threat_types": ["Unknown (JSON Parsing Failed)"],
                    "extracted_text_summary": ocr_text[:200] + "...",
                    "analysis": "The LLM did not return a valid JSON format.",
                    "recommended_action": "Please manually review the raw output below.",
                    "raw_response": llm_text,
                    "ocr_text": ocr_text
                }
                
        except Exception as e:
            logger.error(f"Vision Ollama API error: {e}")
            return {
                "error": f"Failed to communicate with Ollama Vision: {str(e)}"
            }
