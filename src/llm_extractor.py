"""
LLM-based structured data extraction using Ollama with Qwen2.5.
"""
import httpx
import json
import os
import re
from typing import Optional


class LLMExtractor:
    """
    Extract structured data from OCR text using a local LLM via Ollama.
    """

    def __init__(self, model: str = "qwen2.5:3b"):
        self.model = model
        self.ollama_host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self.timeout = 120.0  # 2 minutes for 3B model on CPU

    def _build_prompt(self, ocr_text: str) -> str:
        """Build extraction prompt for the LLM."""
        # Truncate OCR text if too long (keep first 4000 chars to avoid timeout)
        max_chars = 4000
        truncated_text = ocr_text[:max_chars]
        if len(ocr_text) > max_chars:
            truncated_text += "\n... [texte tronqué]"

        return f"""Extrait les données de ce document administratif algérien en JSON. N'invente AUCUNE donnée.

RÈGLES:
1. expediteur: Dernière entité de l'en-tête. Si introuvable: null
2. destinataire: Titre exact après "Monsieur". Si introuvable: null
3. references: Array ["Envoi n° ..."] des références trouvées. Si aucune: []
4. date: Date complète UNIQUEMENT (ex: "Alger, le 18 novembre 2025"). Si incomplète/manquante: null
5. objet: Texte après "Objet:" ou "الموضوع:". Si introuvable: null
6. pieces_jointes: Array ["Un (01) Procès-Verbal", ...]. Si aucune: []
7. copies_a: Array des destinataires en copie. Si aucune: []
8. contenu: TEXTE COMPLET du corps de la lettre (tout entre objet et signature). Combine TOUTES les pages. NE RÉSUME PAS.

IMPORTANT:
- date: Si tu vois "Alger, le NOV 2025" (mois abrégé) ou date incomplète → retourne null
- contenu: COPIE le texte complet, ne résume pas. Combine les pages si plusieurs.

EXEMPLE:
{{
    "expediteur": "DÉPARTEMENT EMPLOI PRÉPARATION",
    "destinataire": "le Secrétaire Général du Ministère de la Défense Nationale",
    "references": ["Envoi n° 4356/2025/SG/MDN/D4 du 27 octobre 2025"],
    "date": null,
    "objet": "A/S de la migration vers le protocole internet",
    "pieces_jointes": ["Un (01) Procès-Verbal de réunion", "Un (01) projet de lettre"],
    "copies_a": ["Monsieur le Général d'Armée, Chef d'État-Major de l'Armée Nationale Populaire"],
    "contenu": "Dans le cadre de la poursuite des travaux relatifs à la migration... [TEXTE COMPLET sans résumer]"
}}

Texte OCR (peut contenir plusieurs pages):
{truncated_text}

JSON:"""

    def _parse_llm_response(self, response: str) -> dict:
        """Parse the LLM response and extract JSON."""
        # Try to find JSON in the response
        response = response.strip()

        # Try direct parsing
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass

        # Try to extract JSON from markdown code block
        json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', response)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        # Try to find JSON object pattern
        json_match = re.search(r'\{[\s\S]*\}', response)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass

        # Return raw response if parsing fails
        return {"raw_response": response, "parsing_error": "Could not parse JSON from LLM response"}

    async def extract_structured_data(self, ocr_text: str) -> dict:
        """
        Send OCR text to Ollama and extract structured data.

        Args:
            ocr_text: Raw OCR text from all pages

        Returns:
            Dictionary with extracted structured data
        """
        prompt = self._build_prompt(ocr_text)

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                response = await client.post(
                    f"{self.ollama_host}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": 0.1,  # Low temperature for consistent extraction
                            "num_predict": 2048,  # Increased for full content
                            "num_ctx": 4096,  # Context window size
                            "top_p": 0.9,
                            "top_k": 40
                        }
                    }
                )
                response.raise_for_status()

                result = response.json()
                llm_output = result.get("response", "")

                return self._parse_llm_response(llm_output)

            except httpx.TimeoutException:
                return {"error": "LLM request timed out (>5 minutes)"}
            except httpx.ConnectError:
                return {"error": f"Cannot connect to Ollama at {self.ollama_host}. Is the service running?"}
            except Exception as e:
                return {"error": f"LLM extraction failed: {str(e)}"}

    async def check_ollama_status(self) -> dict:
        """Check if Ollama is running and the model is available."""
        async with httpx.AsyncClient(timeout=10.0) as client:
            try:
                # Check if Ollama is running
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
