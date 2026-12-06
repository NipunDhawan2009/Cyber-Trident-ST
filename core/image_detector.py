"""
VoxSentinel — Image Deepfake Detector
Orchestrates Hugging Face Vision Transformer models for image deepfake detection.
"""

import time
import io
from PIL import Image
from dataclasses import dataclass, field
from typing import Dict, Optional, List
import json

# Fix for transformers compatibility issue with torch.library.register_fake
try:
    import torch
    if not hasattr(torch.library, "register_fake"):
        import torch.library
        torch.library.register_fake = lambda *args, **kwargs: (lambda f: f)
except Exception:
    pass

from config import RISK_THRESHOLDS, RISK_LABELS, RISK_COLORS


@dataclass
class ImageDetectionResult:
    """Complete image detection analysis result."""
    is_fake: bool = False
    fake_probability: float = 0.0
    risk_level: str = "AUTHENTIC"
    risk_label: str = ""
    risk_color: str = "#10B981"
    method: str = ""
    summary: str = ""
    processing_time: float = 0.0
    model_analytics: Dict = field(default_factory=dict)


class ImageDeepfakeDetector:
    """
    Handles Image Deepfake Detection using Hugging Face pipelines.
    Supports:
    - 'prithivMLmods' (prithivMLmods/Deep-Fake-Detector-v2-Model)
    - 'buildborderless' (buildborderless/CommunityForensics-DeepfakeDet-ViT)
    """

    def __init__(self, method: str = "prithivMLmods"):
        self.method = method
        self.pipeline = None

        # Model paths
        self.MODELS = {
            "prithivMLmods": "prithivMLmods/Deep-Fake-Detector-v2-Model",
            "buildborderless": "buildborderless/CommunityForensics-DeepfakeDet-ViT",
            "SynthID & C2PA": "Metadata Scanner",
        }
        
        # Model analytics (from user specifications)
        self.ANALYTICS = {
            "prithivMLmods": {
                "accuracy": "92.12%",
                "precision_real": "0.9683",
                "recall_real": "0.8708",
                "f1_real": "0.9170",
                "precision_fake": "0.8826",
                "recall_fake": "0.9715",
                "f1_fake": "0.9249",
                "support_total": "56001",
                "description": "ViT trained to classify images as 'Realism' or 'Deepfake'. High recall on deepfakes (0.97)."
            },
            "buildborderless": {
                "accuracy": "97.2%",
                "auc_roc": "0.992",
                "f1_score": "0.968",
                "fp_rate": "2.1%",
                "training_data": "2.7M images, 4803 generators",
                "description": "ViT-Small trained on the largest dataset to-date for detecting AI-generated images."
            },
            "SynthID & C2PA": {
                "accuracy": "100% (If detected)",
                "description": "Scans image EXIF data, PNG headers, and binary manifests for Google SynthID, OpenAI, Midjourney, and C2PA Content Credentials watermarks."
            }
        }

    def _load_model(self):
        """Lazy load the transformers pipeline."""
        if getattr(self, "pipeline", None) is None and getattr(self, "model", None) is None:
            import torch
            device = 0 if torch.cuda.is_available() else -1
            model_id = self.MODELS.get(self.method, self.MODELS["prithivMLmods"])
            
            if self.method == "buildborderless":
                from transformers import AutoImageProcessor, AutoModelForImageClassification
                self.processor = AutoImageProcessor.from_pretrained(model_id)
                self.model = AutoModelForImageClassification.from_pretrained(model_id).to("cuda" if torch.cuda.is_available() else "cpu")
            elif self.method == "SynthID & C2PA":
                # Metadata scanner does not require a Hugging Face model
                self.pipeline = None
            else:
                from transformers import pipeline
                self.pipeline = pipeline("image-classification", model=model_id, device=device)

    def detect(self, image_bytes: bytes) -> ImageDetectionResult:
        """Run deepfake detection on the image."""
        start_time = time.time()
        
        self._load_model()
        
        # Load image
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        # Compress image if it exceeds threshold (1024x1024) to save memory and prevent crashes
        max_size = 1024
        if image.width > max_size or image.height > max_size:
            image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            
        if self.method == "buildborderless":
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            # The HF preprocessor config for this model is incorrectly saved with 440x440.
            # We must override it by explicitly passing size to the processor!
            inputs = self.processor(images=image, size={"height": 384, "width": 384}, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
            
            predicted_class_id = logits.argmax(-1).item()
            label = self.model.config.id2label[predicted_class_id].lower()
            probs = torch.nn.functional.softmax(logits, dim=-1)[0]
            score = probs[predicted_class_id].item()
            
            if 'fake' in label or 'ai' in label or 'generated' in label or label == '1':
                fake_probability = score * 100
            elif 'real' in label or 'authentic' in label or label == '0':
                fake_probability = (1.0 - score) * 100
            else:
                fake_probability = score * 100 if 'fake' in label else (1 - score) * 100
        elif self.method == "SynthID & C2PA":
            fake_probability, specific_summary = self._scan_metadata(image, image_bytes)
        else:
            # Run inference for prithivMLmods
            results = self.pipeline(image)
            fake_probability = 0.0
            # Labels: 'Deepfake', 'Realism'
            for res in results:
                if res['label'].lower() == 'deepfake':
                    fake_probability = res['score'] * 100
                    break

        elapsed = time.time() - start_time

        # Determine risk level
        risk_level = "AUTHENTIC"
        for level, (low, high) in RISK_THRESHOLDS.items():
            if low <= fake_probability <= high:
                risk_level = level
                break

        display_names = {
            "prithivMLmods": "Vision Detector A",
            "buildborderless": "Vision Detector B",
            "SynthID & C2PA": "Metadata & Provenance Scanner",
        }
        summary = f"Detected using {display_names.get(self.method, self.method)}. "
        if self.method == "SynthID & C2PA" and 'specific_summary' in locals():
            summary += specific_summary
        else:
            summary += f"Probability of AI generation: {fake_probability:.1f}%."

        return ImageDetectionResult(
            is_fake=fake_probability >= 50,
            fake_probability=fake_probability,
            risk_level=risk_level,
            risk_label=RISK_LABELS.get(risk_level, ""),
            risk_color=RISK_COLORS.get(risk_level, "#10B981"),
            method=self.method,
            summary=summary,
            processing_time=round(elapsed, 2),
            model_analytics=self.ANALYTICS.get(self.method, {})
        )

    def _scan_metadata(self, image: Image.Image, image_bytes: bytes):
        """Scans image EXIF, PNG info, and raw bytes for AI provenance watermarks like Google SynthID, C2PA, and OpenAI signatures."""
        metadata_findings = []
        is_ai_generated = False
        all_metadata = {}
        
        # Check EXIF
        try:
            exif = image.getexif()
            if exif:
                from PIL.ExifTags import TAGS
                for k, v in exif.items():
                    tag = TAGS.get(k, k)
                    val_str = str(v)
                    all_metadata[f"EXIF - {tag}"] = val_str[:300]
                    
                    lower_val = val_str.lower()
                    if "google" in lower_val and "synthid" in lower_val:
                        is_ai_generated = True
                        metadata_findings.append(f"SynthID Watermark found in EXIF {tag}")
                    elif "openai" in lower_val or "chatgpt" in lower_val or "dall-e" in lower_val:
                        is_ai_generated = True
                        metadata_findings.append(f"OpenAI signature found in EXIF {tag}")
                    elif "midjourney" in lower_val:
                        is_ai_generated = True
                        metadata_findings.append(f"Midjourney signature found in EXIF {tag}")
                        
                # Also try extracting deeper IFD tags (like camera settings)
                for ifd_id in [34665, 34853]: # ExifOffset, GPSInfo
                    try:
                        ifd_data = exif.get_ifd(ifd_id)
                        for k, v in ifd_data.items():
                            tag = TAGS.get(k, k)
                            all_metadata[f"EXIF IFD - {tag}"] = str(v)[:300]
                    except Exception:
                        pass
        except Exception:
            pass
                    
        # Check PNG info (tEXt chunks)
        try:
            if hasattr(image, "info"):
                for k, v in image.info.items():
                    all_metadata[f"PNG Info - {k}"] = str(v)[:300]
                    lower_val = str(v).lower()
                    if "synthid" in lower_val:
                        is_ai_generated = True
                        metadata_findings.append("Google SynthID provenance detected in PNG info.")
                    elif "openai" in lower_val or "dall-e" in lower_val:
                        is_ai_generated = True
                        metadata_findings.append("OpenAI provenance metadata detected in PNG info.")
                    elif "c2pa" in str(k).lower():
                        is_ai_generated = True
                        metadata_findings.append("C2PA Content Credentials AI provenance detected.")
        except Exception:
            pass
            
        # Ensure we don't return an empty dict if there's no metadata
        if not all_metadata:
            all_metadata["Status"] = "No EXIF or PNG metadata found in this file (Likely stripped or unsupported format)."
            
        # Save raw metadata to analytics for UI rendering
        if "SynthID & C2PA" in self.ANALYTICS:
            self.ANALYTICS["SynthID & C2PA"]["raw_metadata"] = all_metadata
        
        # Check raw bytes for C2PA manifest or XMP
        try:
            raw_sample = image_bytes[:20000].lower()
            if b"synthid" in raw_sample:
                is_ai_generated = True
                metadata_findings.append("SynthID deep watermark trace detected in file header.")
            if b"c2pa" in raw_sample and "C2PA" not in "".join(metadata_findings):
                is_ai_generated = True
                metadata_findings.append("C2PA Content Credentials manifest detected.")
        except Exception:
            pass
                
        if is_ai_generated:
            # 99% confident if a digital signature is physically embedded
            return 99.0, "Proven AI Generation: " + " | ".join(metadata_findings)
        else:
            return 5.0, "No standard C2PA metadata, EXIF anomalies, or Google SynthID digital watermarks detected in the file."
