"""
Vision Language Model (VLM) Integration
Supports Qwen3-VL-4B-Instruct for medical document understanding
"""

import logging
import torch
from typing import Optional, Tuple
from PIL import Image
import base64
from io import BytesIO

logger = logging.getLogger(__name__)


class MedicalVLM:
    """
    Vision Language Model for fertility-related medical document analysis.
    - Reads: hormone panels, lab tables, ultrasound images, cycle charts
    - Quantization: 4-bit for fast inference
    - Model: Qwen3-VL-4B-Instruct (recommended) or Phi-4-Vision
    """

    def __init__(self, model_name: str = "Qwen/Qwen2-VL-2B-Instruct"):
        """
        Initialize VLM.

        Args:
            model_name: Model identifier from Hugging Face
        """
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            logger.info(f"Loading VLM: {model_name} on {self.device}...")

            # Use quantization for smaller models
            from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
            import bitsandbytes

            # 4-bit quantization config
            bnb_config = {
                "load_in_4bit": True,
                "bnb_4bit_use_double_quant": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_compute_dtype": torch.float16,
            }

            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_name, device_map="auto", **bnb_config
            )
            self.processor = AutoProcessor.from_pretrained(model_name)

            logger.info("✓ VLM loaded with 4-bit quantization")

        except Exception as e:
            logger.warning(f"Could not load Qwen VLM: {e}. Trying alternative...")
            self._load_fallback_vlm()

    def _load_fallback_vlm(self):
        """Fallback to LLaVA if Qwen unavailable."""
        try:
            from transformers import AutoProcessor, LlavaForConditionalGeneration

            self.model = LlavaForConditionalGeneration.from_pretrained(
                "llava-hf/llava-1.5-7b-hf", device_map="auto", load_in_4bit=True
            )
            self.processor = AutoProcessor.from_pretrained(
                "llava-hf/llava-1.5-7b-hf"
            )
            logger.info("✓ Fallback LLaVA model loaded")
        except Exception as e:
            logger.error(f"Failed to load any VLM: {e}")
            raise

    def analyze_image(
        self, image: Image.Image, query: str, max_tokens: int = 1024
    ) -> str:
        """
        Analyze medical image with vision understanding.

        Args:
            image: PIL Image object
            query: Question about the image
            max_tokens: Max generation length

        Returns:
            Analysis text
        """
        try:
            # Prepare inputs
            inputs = self.processor(
                images=image, text=query, return_tensors="pt"
            ).to(self.device)

            # Generate response
            with torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=0.7,
                    top_p=0.9,
                )

            response = self.processor.decode(output[0], skip_special_tokens=True)
            logger.info("✓ Image analysis complete")
            return response

        except Exception as e:
            logger.error(f"VLM analysis error: {e}")
            return f"Error analyzing image: {str(e)}"

    def extract_medical_data(self, image: Image.Image) -> dict:
        """
        Extract structured medical data from image (tables, numbers, findings).

        Args:
            image: PIL Image of medical document

        Returns:
            Extracted data dict with OCR text, tables, key values
        """
        query = """
        Extract ALL medical data from this image:
        1. NUMBERS: List every value (hormone levels, counts, measurements)
        2. TABLES: Convert any tables to structured format
        3. LABELS: All medical terms and test names
        4. UNITS: Units of measurement
        5. REFERENCE_RANGES: Normal ranges if shown
        
        Format as JSON-like structure.
        """

        result_text = self.analyze_image(image, query, max_tokens=2048)

        return {
            "raw_extraction": result_text,
            "extracted_at": __import__("datetime").datetime.now().isoformat(),
        }

    def read_hormone_panel(self, image: Image.Image) -> dict:
        """
        Specialized analysis for hormone panels.
        Extracts: AMH, FSH, LH, Estradiol, Progesterone, Testosterone, etc.
        """
        query = """
        Analyze this hormone panel report. For each hormone shown:
        - Extract the exact value
        - Note the unit (ng/mL, mIU/mL, etc.)
        - Record the reference range if shown
        - Identify the cycle day if mentioned
        
        List in this exact format:
        HORMONE_NAME: value | unit | reference_range | cycle_day
        """

        response = self.analyze_image(image, query, max_tokens=1024)
        return {"hormone_panel_analysis": response}

    def assess_ultrasound(self, image: Image.Image) -> dict:
        """
        Analyze ultrasound images for:
        - Follicle count and sizes
        - Ovarian volume
        - Endometrial thickness
        - Polycystic features (for PCOS)
        """
        query = """
        Analyze this ultrasound image. Report:
        1. FOLLICLES: Count and sizes in mm
        2. OVARY_SIZE: Dimensions in cm³ or mm
        3. ENDOMETRIUM: Thickness in mm
        4. FINDINGS: Any abnormalities, polycystic pattern, etc.
        5. IMPRESSION: Radiologist's conclusion
        
        Be precise with measurements and structured.
        """

        response = self.analyze_image(image, query, max_tokens=1024)
        return {"ultrasound_analysis": response}
