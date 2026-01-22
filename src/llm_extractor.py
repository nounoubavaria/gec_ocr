"""
OCR extraction using Ollama with DeepSeek-OCR vision model.
Supports multiple extraction modes based on DeepSeek-OCR documentation.
"""
import httpx
import base64
import os
import re
from io import BytesIO
from PIL import Image
from typing import List, Optional


# Available OCR modes based on DeepSeek-OCR documentation
OCR_MODES = {
    "ocr": {
        "prompt": "Free OCR.",
        "description": "Basic OCR - extracts text freely"
    },
    "text": {
        "prompt": "Extract the text in the image.",
        "description": "Text extraction mode"
    },
    "markdown": {
        "prompt": "<|grounding|>Convert the document to markdown.",
        "description": "Converts document to markdown format"
    },
    "layout": {
        "prompt": "<|grounding|>Given the layout of the image.",
        "description": "Analyzes document layout structure"
    },
    "figure": {
        "prompt": "Parse the figure.",
        "description": "Parses figures and charts"
    },
    "grounding": {
        "prompt": "<|grounding|>OCR the text in this image.",
        "description": "OCR with bounding box coordinates"
    }
}

DEFAULT_MODE = "ocr"


class LLMExtractor:
    """
    Extract text from images using DeepSeek-OCR via Ollama.
    """

    def __init__(self, model: str = "deepseek-ocr"):
        self.model = model
        self.ollama_host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self.timeout = 180.0  # 3 minutes per page on CPU

    @staticmethod
    def get_available_modes() -> dict:
        """Return all available OCR modes."""
        return {mode: info["description"] for mode, info in OCR_MODES.items()}

    @staticmethod
    def get_prompt_for_mode(mode: str) -> str:
        """Get the prompt for a given mode."""
        if mode not in OCR_MODES:
            mode = DEFAULT_MODE
        return OCR_MODES[mode]["prompt"]

    def _image_to_base64(self, pil_image: Image.Image) -> str:
        """Convert PIL image to base64 string."""
        # Convert to RGB if necessary (handles RGBA, P mode, etc.)
        if pil_image.mode not in ('RGB', 'L'):
            pil_image = pil_image.convert('RGB')

        buffer = BytesIO()
        pil_image.save(buffer, format="JPEG", quality=95)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def _remove_repetitive_patterns(self, text: str, min_repeats: int = 5) -> str:
        """
        Detect and remove repetitive patterns that indicate model hallucination.
        Common with Arabic text where phrases like "الدائرة:" get repeated many times.
        """
        lines = text.split('\n')
        cleaned_lines = []

        for line in lines:
            # Check for repetitive short patterns (3-30 chars repeated)
            is_repetitive = False

            # Try different pattern lengths
            for pattern_len in range(3, min(31, len(line) // min_repeats + 1)):
                # Extract potential pattern from start of line
                pattern = line[:pattern_len]
                if not pattern.strip():
                    continue

                # Count occurrences
                count = line.count(pattern)

                # If pattern repeats too many times, it's likely hallucination
                if count >= min_repeats and len(pattern) * count > len(line) * 0.5:
                    is_repetitive = True
                    break

            # Also check for repeated words/phrases using regex
            if not is_repetitive:
                # Find any sequence that repeats 5+ times consecutively
                repeat_match = re.search(r'(.{3,30}?)\1{4,}', line)
                if repeat_match:
                    is_repetitive = True

            if not is_repetitive:
                cleaned_lines.append(line)
            # If repetitive, we skip the line entirely

        return '\n'.join(cleaned_lines)

    def _clean_ocr_output(self, raw_text: str, mode: str) -> str:
        """
        Clean DeepSeek-OCR output based on the mode used.
        """
        # For grounding mode, extract text from <|ref|> tags
        if mode == "grounding":
            ref_pattern = r'<\|ref\|>(.*?)<\|/ref\|>'
            matches = re.findall(ref_pattern, raw_text)
            if matches:
                cleaned_text = '\n'.join(matches)
            else:
                cleaned_text = raw_text
        else:
            # For other modes, just clean up special tags if present
            cleaned_text = re.sub(r'<\|[^|]+\|>', '', raw_text)
            cleaned_text = re.sub(r'<\|/[^|]+\|>', '', cleaned_text)
            cleaned_text = re.sub(r'\[\[[^\]]+\]\]', '', cleaned_text)

        # Remove repetitive patterns (hallucination detection)
        cleaned_text = self._remove_repetitive_patterns(cleaned_text)

        # Clean up extra whitespace
        cleaned_text = re.sub(r'\n{3,}', '\n\n', cleaned_text)
        return cleaned_text.strip()

    async def extract_text_from_image(
        self,
        pil_image: Image.Image,
        mode: str = DEFAULT_MODE
    ) -> str:
        """
        Send image to DeepSeek-OCR and get extracted text.

        Args:
            pil_image: PIL Image object
            mode: OCR mode (ocr, text, markdown, layout, figure, grounding)

        Returns:
            Extracted text from the image
        """
        image_base64 = self._image_to_base64(pil_image)
        prompt = self.get_prompt_for_mode(mode)

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                response = await client.post(
                    f"{self.ollama_host}/api/chat",
                    json={
                        "model": self.model,
                        "messages": [
                            {
                                "role": "user",
                                "content": prompt,
                                "images": [image_base64]
                            }
                        ],
                        "stream": False,
                        "options": {
                            "temperature": 0.0,
                            "num_predict": 4096
                        }
                    }
                )
                response.raise_for_status()

                result = response.json()
                message = result.get("message", {})
                raw_text = message.get("content", "").strip()

                return self._clean_ocr_output(raw_text, mode)

            except httpx.TimeoutException:
                return "[Error: OCR request timed out]"
            except httpx.ConnectError:
                return f"[Error: Cannot connect to Ollama at {self.ollama_host}]"
            except Exception as e:
                return f"[Error: OCR failed - {str(e)}]"

    async def extract_all_pages(
        self,
        images: List[Image.Image],
        mode: str = DEFAULT_MODE
    ) -> dict:
        """
        Extract text from all PDF page images.

        Args:
            images: List of PIL Image objects (one per page)
            mode: OCR mode to use

        Returns:
            Dictionary with pages array, total_pages, and mode used
        """
        # Validate mode
        if mode not in OCR_MODES:
            mode = DEFAULT_MODE

        pages_data = []

        for i, pil_image in enumerate(images):
            print(f"Processing page {i+1}/{len(images)} with DeepSeek-OCR (mode: {mode})...")

            text = await self.extract_text_from_image(pil_image, mode)

            page_info = {
                "page_number": i + 1,
                "text": text
            }
            pages_data.append(page_info)
            print(f"Page {i+1}: extracted {len(text)} characters")

        return {
            "pages": pages_data,
            "total_pages": len(pages_data),
            "mode": mode
        }

    async def check_ollama_status(self) -> dict:
        """Check if Ollama is running and the model is available."""
        async with httpx.AsyncClient(timeout=10.0) as client:
            try:
                response = await client.get(f"{self.ollama_host}/api/tags")
                response.raise_for_status()

                models = response.json().get("models", [])
                model_names = [m.get("name", "") for m in models]

                has_model = any(self.model in name for name in model_names)

                return {
                    "ollama_running": True,
                    "model_available": has_model,
                    "model_name": self.model,
                    "available_models": model_names,
                    "available_modes": self.get_available_modes(),
                    "message": "Ready" if has_model else f"Model {self.model} not found. Run: docker exec ollama-service ollama pull {self.model}"
                }

            except httpx.ConnectError:
                return {
                    "ollama_running": False,
                    "model_available": False,
                    "message": f"Cannot connect to Ollama at {self.ollama_host}"
                }
            except Exception as e:
                return {
                    "ollama_running": False,
                    "model_available": False,
                    "message": f"Error checking Ollama: {str(e)}"
                }
