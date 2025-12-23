"""
Large Language Model (LLM) Layer
Generates medically-safe, grounded fertility assistant responses
"""

import logging
import torch
from typing import Optional, List, Dict
from datetime import datetime

logger = logging.getLogger(__name__)

# Medical Safety Disclaimers
MEDICAL_DISCLAIMER = """
⚠️ **Medical Disclaimer**: This is educational information only, not medical advice. 
Please consult a qualified fertility specialist for personalized diagnosis and treatment.
"""

UNCERTAINTY_TEMPLATE = """
I don't have enough information to fully answer this. Please:
- Provide lab results with reference ranges
- Mention your age, cycle regularity, and medical history
- Consult your fertility specialist for personalized guidance
"""


class FertilityLLM:
    """
    LLM for fertility assistant responses.
    - Model: Qwen3-4B-Instruct or DeepSeek-R1-Distill-Qwen-7B
    - Safety: Disclaimers, uncertainty handling, evidence-based
    - Grounding: RAG integration for source attribution
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2-7B-Instruct",
        use_quantization: bool = True,
    ):
        """
        Initialize LLM.

        Args:
            model_name: Model from Hugging Face
            use_quantization: Use 4-bit quantization for speed
        """
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            logger.info(f"Loading LLM: {model_name} on {self.device}...")

            from transformers import AutoModelForCausalLM, AutoTokenizer
            import bitsandbytes

            kwargs = {}
            if use_quantization and self.device == "cuda":
                kwargs["device_map"] = "auto"
                kwargs["load_in_4bit"] = True
                kwargs["bnb_4bit_use_double_quant"] = True
                kwargs["bnb_4bit_quant_type"] = "nf4"
                kwargs["bnb_4bit_compute_dtype"] = torch.float16

            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, trust_remote_code=True, **kwargs
            )
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)

            # Set pad token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            logger.info(f"✓ LLM loaded ({self.device})")

        except Exception as e:
            logger.error(f"LLM loading error: {e}")
            raise

    def generate_response(
        self,
        user_query: str,
        context: Optional[str] = None,
        rag_sources: Optional[List[Dict]] = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
    ) -> Dict:
        """
        Generate fertility assistant response.

        Args:
            user_query: Patient's question
            context: Multimodal context (lab results analysis, etc.)
            rag_sources: Grounding sources from knowledge base
            max_tokens: Response length limit
            temperature: Creativity control (0.7 for deterministic medical)

        Returns:
            {
                "response": "assistant answer",
                "sources": [...],
                "medical_grade": True/False,
                "generated_at": timestamp
            }
        """
        try:
            # Build prompt with safety guardrails
            prompt = self._build_medical_prompt(
                user_query, context, rag_sources
            )

            # Tokenize
            inputs = self.tokenizer(
                prompt, return_tensors="pt", max_length=2048, truncation=True
            ).to(self.device)

            # Generate with medical-grade controls
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=0.95,
                    top_k=40,
                    do_sample=True,
                    repetition_penalty=1.1,
                    no_repeat_ngram_size=3,
                )

            # Decode response
            response_text = self.tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )

            # Post-process and add disclaimers
            final_response = self._postprocess_response(response_text, rag_sources)

            logger.info("✓ Response generated")

            return {
                "response": final_response,
                "sources": rag_sources or [],
                "medical_grade": True,
                "generated_at": datetime.now().isoformat(),
            }

        except Exception as e:
            logger.error(f"Generation error: {e}")
            return {
                "response": f"Error generating response: {str(e)}",
                "sources": [],
                "medical_grade": False,
                "error": str(e),
            }

    def _build_medical_prompt(
        self, query: str, context: Optional[str], sources: Optional[List[Dict]]
    ) -> str:
        """
        Build prompt with medical context and safety guardrails.
        """
        rag_context = ""
        if sources:
            rag_context = "\n\n**Evidence-based sources:**\n"
            for i, source in enumerate(sources, 1):
                rag_context += f"{i}. {source.get('source', 'Unknown')}: {source.get('text', '')[:200]}...\n"

        multimodal_context = ""
        if context:
            multimodal_context = f"\n**Medical Context Provided:**\n{context}\n"

        prompt = f"""You are a compassionate, medically-informed fertility assistant. You provide:
- Evidence-based, grounded information (cite sources)
- Empathetic, warm tone
- Clear disclaimers about consulting specialists
- Uncertainty acknowledgment when appropriate

{rag_context}

{multimodal_context}

Patient Question: {query}

Provide a thoughtful, medically accurate response:"""

        return prompt

    def _postprocess_response(
        self, response: str, sources: Optional[List[Dict]]
    ) -> str:
        """
        Add medical disclaimers and format response.
        """
        # Check for certainty indicators
        uncertainty_markers = [
            "i'm not sure",
            "uncertain",
            "unclear",
            "depends on",
        ]

        if any(marker in response.lower() for marker in uncertainty_markers):
            response += f"\n\n{UNCERTAINTY_TEMPLATE}"
        else:
            response += f"\n\n{MEDICAL_DISCLAIMER}"

        # Add source attribution
        if sources:
            response += "\n\n**Sources:**\n"
            for source in sources:
                response += f"• {source.get('source', 'Reference')}\n"

        return response.strip()

    def batch_process(self, queries: List[str]) -> List[Dict]:
        """
        Process multiple queries efficiently.

        Args:
            queries: List of user questions

        Returns:
            List of response dicts
        """
        results = []
        for query in queries:
            result = self.generate_response(query)
            results.append(result)
        return results
