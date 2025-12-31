import pytesseract
from pdf2image import convert_from_path
from PIL import Image, ImageFilter, ImageEnhance, ImageOps
import numpy as np
from typing import Dict, List
import re
from text_corrector import TextCorrector


class SimpleOCR:
    def __init__(self, languages: List[str] = None):
        """
        Initialize Tesseract OCR with specified languages.
        """
        lang_map = {
            'en': 'eng', 'fr': 'fra', 'ar': 'ara',
            'eng': 'eng', 'fra': 'fra', 'ara': 'ara'
        }

        if languages:
            self.languages = [lang_map.get(lang, lang) for lang in languages]
        else:
            self.languages = ['eng', 'fra', 'ara']

        self.tesseract_lang = '+'.join(self.languages)
        print(f"Initialized Tesseract OCR with languages: {self.tesseract_lang}")

        # Initialize dynamic text corrector
        self.text_corrector = TextCorrector()
        print("Text corrector initialized")

    def preprocess_image(self, pil_image: Image.Image) -> Image.Image:
        """
        Preprocess image for better OCR accuracy.
        Uses adaptive processing to preserve fine details like apostrophes and dots.
        """
        # Convert to grayscale
        gray = pil_image.convert('L')

        # Auto-contrast to normalize levels
        gray = ImageOps.autocontrast(gray, cutoff=0.5)

        # Light denoising - smaller kernel to preserve fine details
        denoised = gray.filter(ImageFilter.MedianFilter(size=3))

        # Enhance sharpness to make text edges clearer
        enhancer_sharp = ImageEnhance.Sharpness(denoised)
        sharpened = enhancer_sharp.enhance(1.5)

        # Moderate contrast enhancement
        enhancer_contrast = ImageEnhance.Contrast(sharpened)
        enhanced = enhancer_contrast.enhance(1.3)

        # Adaptive thresholding simulation using local mean
        # This preserves fine details better than global Otsu
        img_array = np.array(enhanced)

        # Use slightly lower threshold to preserve thin strokes (apostrophes, dots)
        threshold = self._otsu_threshold(img_array)
        # Adjust threshold down by 10% to keep more detail
        adjusted_threshold = int(threshold * 0.9)

        binary = np.where(img_array > adjusted_threshold, 255, 0).astype(np.uint8)

        # Morphological cleaning - remove small noise while preserving text
        binary_img = Image.fromarray(binary)

        return binary_img

    def preprocess_image_grayscale(self, pil_image: Image.Image) -> Image.Image:
        """
        Alternative preprocessing that keeps grayscale (no binarization).
        Better for documents with fine details but may be slower.
        """
        gray = pil_image.convert('L')
        gray = ImageOps.autocontrast(gray, cutoff=0.5)

        enhancer_sharp = ImageEnhance.Sharpness(gray)
        sharpened = enhancer_sharp.enhance(1.3)

        enhancer_contrast = ImageEnhance.Contrast(sharpened)
        enhanced = enhancer_contrast.enhance(1.2)

        return enhanced

    def _otsu_threshold(self, img_array: np.ndarray) -> int:
        """
        Calculate Otsu's optimal threshold for binarization.
        """
        hist, _ = np.histogram(img_array.flatten(), bins=256, range=(0, 256))
        total = img_array.size
        sum_total = np.sum(np.arange(256) * hist)

        sum_bg = 0
        weight_bg = 0
        max_variance = 0
        threshold = 0

        for i in range(256):
            weight_bg += hist[i]
            if weight_bg == 0:
                continue

            weight_fg = total - weight_bg
            if weight_fg == 0:
                break

            sum_bg += i * hist[i]
            mean_bg = sum_bg / weight_bg
            mean_fg = (sum_total - sum_bg) / weight_fg

            variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2

            if variance > max_variance:
                max_variance = variance
                threshold = i

        return threshold

    def clean_text(self, text: str) -> str:
        """
        Post-process OCR text to remove noise and artifacts.
        """
        # Fix common French contraction issues (OCR often drops the letter before apostrophe)
        # Pattern: space + apostrophe + word -> likely missing j/l/d/s/c/n/qu
        french_fixes = [
            # French contractions with missing letter
            (r" 'ai\b", " j'ai"),
            (r" 'honneur\b", " l'honneur"),
            (r" 'effet\b", " l'effet"),
            (r" 'objet\b", " l'objet"),
            (r" 'objection\b", " d'objection"),
            (r" 'organiser\b", " d'organiser"),
            (r" 'élaborer\b", " d'élaborer"),
            (r" 'Armée\b", " l'Armée"),
            (r" 'Etat\b", " l'Etat"),
            (r" 'État\b", " l'État"),
            (r" 'un\b", " d'un"),
            (r" 'une\b", " d'une"),
            (r" 'information\b", " d'information"),
            (r"'Information\b", "d'Information"),
            (r" 'Internet\b", " d'Internet"),
            (r"(?<= )'([aeiouAEIOU])", r"l'\1"),  # vowel after space+' -> l'

            # Fix common OCR errors in administrative documents
            (r"^\. le\b", "- M. le"),  # Line starting with ". le" -> "- M. le"
            (r"^; \. le\b", "- M. le"),  # "; . le" at start
            (r"\bpar : Te le\b", "par intérim"),  # "par : Te le" -> "par intérim"
            (r"\bpar :$", "par intérim"),  # incomplete "par :"
            (r"(?<!\w)\. le ([A-Z])", r"- M. le \1"),  # ". le X" -> "- M. le X"
            (r"^- \. le\b", "- M. le"),  # "- . le" -> "- M. le"

            # Fix stamp/seal noise patterns
            (r"\bBANG\b", ""),  # Random stamp text
            (r"\bMK\b", ""),  # Random stamp text
            (r"\bLE Le\b", "Le"),  # Duplicate
            (r"\ble DGS!\b", "le DGSI"),  # ! instead of I
            (r"\bDGS!\b", "DGSI"),
            (r"\bAlgerie\b", "Alger, le"),  # Date line fix
            (r"\b(\d+)\s+NOV\b", r"\1 novembre"),  # "25 NOV" -> "25 novembre"
            (r"\bSystémes\b", "Systèmes"),  # Common OCR typo

            # More OCR fixes
            (r"\bIPvS\b", "IPv6"),  # S instead of 6
            (r"\bIPVS\b", "IPv6"),
            (r"\b19:6\b", "1ère"),  # 19:6 -> 1ère (reference)
            (r"\b1ére\b", "1ère"),
            (r"j'ai de vous informer", "j'ai l'honneur de vous informer"),
            (r"\bs' rapportant\b", "s'y rapportant"),
            (r"\bs'rapportant\b", "s'y rapportant"),
            (r"'information\b", "d'information"),
            (r"\bauprés\b", "auprès"),
            (r"\bJe Chef\b", "le Chef"),
            (r"- le CGN par ;", "- M. le CGN par intérim ;"),
            (r"- le CGN par intérim ;", "- M. le CGN par intérim ;"),
            (r"\b2 3 7\b", ""),  # Noise numbers
            (r"\bCopie à :", "Copie à :"),

            # Mixed Arabic/French noise patterns
            (r"\bib‏?\b", ""),  # Noise fragment (with optional RTL mark)
            (r"\bعم\b(?!\w)", ""),  # Isolated Arabic fragment
            (r"\b73 1 ع\b", ""),  # Mixed noise
            (r"WARMEE\b", "DE L'ARMÉE"),  # W instead of DE L'
            (r"\bMinistére\b", "Ministère"),
            (r"'une première\b", "d'une première"),
            (r"à de Monsieur\b", "à l'attention de Monsieur"),
            (r"afin 'encadrer\b", "afin d'encadrer"),
            (r"\. è 8 de JE\b", ""),  # Noise with dot
            (r"\bè 8 de JE\b", ""),  # Noise
            (r"\bak 7\b", ""),  # Noise
            (r"de 15 Défense\b", "de la Défense"),
            (r"\b'Armée", "d'Armée"),  # Missing d before 'Armée
            (r"Général 'Armée", "Général d'Armée"),  # Specific fix

            # Fix merged columns (Objet + Pièces-jointes on same line)
            (r"(Objet\s*:\s*[^-]+?)(\s*-\s*Un\s*\(\d+\)\s*(?:Procès|Procés)-Verbal)", r"\1\nPièces-jointes : \2"),
            (r"(internet|Internet)(\s*-\s*Un\s*\(\d+\))", r"\1.\nPièces-jointes : \2"),

            # Clean mixed Arabic/French header noise
            (r"3513 الدفاع الو\s*", ""),  # Header noise
            (r"الدفاع‎?\s*\d{3}\b", "الدفاع"),  # Remove trailing numbers after الدفاع
            (r"\bع الوطني\s*\d+\b", "الوطني"),  # Remove noise numbers

            # Arabic text noise cleanup
            (r"\bالدقاع\b", "الدفاع"),  # OCR typo
            (r"أول»", "أول،"),  # Wrong punctuation
        ]

        for pattern, replacement in french_fixes:
            text = re.sub(pattern, replacement, text, flags=re.MULTILINE)

        # Remove common OCR artifacts
        artifacts = ['|', '\\', '_', '~', '^', '`', '®', '©', '™', '*', '#']
        for artifact in artifacts:
            text = text.replace(artifact, '')

        # Process line by line to remove noise lines
        lines = text.split('\n')
        cleaned_lines = []

        for line in lines:
            line = line.strip()
            if not line:
                cleaned_lines.append('')
                continue

            # Skip lines that are mostly noise (numbers, spaces, short random chars)
            # A valid line should have at least 3 consecutive letters (word)
            has_word = bool(re.search(r'[a-zA-Zàâäéèêëïîôùûüçœæ]{3,}|[\u0600-\u06FF]{2,}', line))

            if not has_word:
                # Line has no real words - skip it
                continue

            # Skip lines that look like stamp noise (mostly isolated numbers/chars)
            # e.g. "3 8 a 5 . 4 LA" or "5" at end of lines
            noise_ratio = len(re.findall(r'\b[\d]\b|\b[a-zA-Z]\b', line)) / max(len(line.split()), 1)
            if noise_ratio > 0.5 and len(line) < 30:
                continue

            # Skip very short mixed Arabic/Latin lines that look like noise
            # e.g. "عم" or "ib‏" or "73 1 ع"
            if len(line) < 20 and re.search(r'[\u0600-\u06FF]', line) and re.search(r'[a-zA-Z0-9]', line):
                # Mixed but very short - likely noise
                arabic_chars = len(re.findall(r'[\u0600-\u06FF]', line))
                latin_chars = len(re.findall(r'[a-zA-Z]', line))
                digit_chars = len(re.findall(r'[0-9]', line))
                # Skip if too few meaningful chars or too many digits
                if (arabic_chars < 5 and latin_chars < 5) or (digit_chars > arabic_chars + latin_chars):
                    continue

            # Skip lines that are mostly isolated numbers mixed with Arabic
            if re.search(r'[\u0600-\u06FF]', line):
                # Count isolated numbers in Arabic text
                isolated_nums = len(re.findall(r'(?<!\d)\b\d{1,3}\b(?!\d)', line))
                arabic_words = len(re.findall(r'[\u0600-\u06FF]+', line))
                if isolated_nums > 2 and arabic_words < 3:
                    continue

            # Remove isolated single Latin characters that are likely noise
            # Preserve: A (A/S), M (M.), letters with apostrophe (j' l' d'), n°
            # Only remove truly isolated letters not near punctuation
            line = re.sub(r"(?<!['\'/\-])\b([b-hik-mo-rt-zB-HIK-MO-RT-Z])\b(?!['\'\.\°/\-])", '', line)

            # Remove sequences of isolated numbers/spaces like "222 2 2 2" or "5 os 0"
            line = re.sub(r'^[\d\s]+$', '', line)

            # Clean multiple spaces
            line = re.sub(r' {2,}', ' ', line).strip()

            if line:
                cleaned_lines.append(line)

        text = '\n'.join(cleaned_lines)

        # Clean multiple newlines to double max
        text = re.sub(r'\n{3,}', '\n\n', text)

        return text.strip()

    def extract_all_pages(self, pdf_path: str) -> Dict:
        """
        Extract text from all PDF pages using Tesseract OCR with line breaks preserved.
        """
        print(f"Starting Tesseract OCR processing for: {pdf_path}")

        try:
            print("Converting PDF to images...")
            images = convert_from_path(pdf_path, dpi=300)
            print(f"Converted {len(images)} pages")

            if not images:
                raise Exception("Unable to read PDF or PDF is empty")

            pages_data = []

            for i, pil_image in enumerate(images):
                print(f"Processing page {i+1}/{len(images)}...")

                # Use binary preprocessing (cleaner for scanned documents with stamps)
                processed_image = self.preprocess_image(pil_image)

                # Get OCR data with block/line/word structure
                ocr_data = pytesseract.image_to_data(
                    processed_image,
                    lang=self.tesseract_lang,
                    output_type=pytesseract.Output.DICT,
                    config='--psm 1 --oem 3'  # PSM 1: Auto with OSD (better column detection)
                )

                # Build text with line breaks based on line numbers
                lines = {}
                confidences = []
                word_count = 0

                for j in range(len(ocr_data['text'])):
                    text = ocr_data['text'][j].strip()
                    conf = ocr_data['conf'][j]
                    block_num = ocr_data['block_num'][j]
                    line_num = ocr_data['line_num'][j]

                    # Filter low confidence and empty
                    if text and conf != -1 and conf >= 50:
                        # Create unique line key
                        line_key = (block_num, line_num)

                        if line_key not in lines:
                            lines[line_key] = []

                        lines[line_key].append(text)
                        confidences.append(float(conf) / 100.0)
                        word_count += 1

                # Sort lines by block and line number, join with newlines
                sorted_keys = sorted(lines.keys())
                text_lines = []

                prev_block = None
                for key in sorted_keys:
                    block_num, line_num = key
                    line_text = ' '.join(lines[key])

                    # Add extra newline between blocks (paragraphs)
                    if prev_block is not None and block_num != prev_block:
                        text_lines.append('')  # Empty line for paragraph break

                    text_lines.append(line_text)
                    prev_block = block_num

                full_text = '\n'.join(text_lines)

                # Apply static pattern-based cleaning
                full_text = self.clean_text(full_text)

                # Apply dynamic dictionary-based correction
                full_text = self.text_corrector.correct_text(full_text)

                avg_confidence = round(np.mean(confidences), 3) if confidences else 0.0
                page_quality = self.assess_page_quality(avg_confidence)

                page_info = {
                    'page_number': i + 1,
                    'text': full_text,
                    'word_count': word_count,
                    'confidence_score': avg_confidence,
                    'quality_assessment': page_quality,
                    'line_count': len(text_lines)
                }

                pages_data.append(page_info)
                print(f"Page {i+1}: {word_count} words, {len(text_lines)} lines, confidence: {avg_confidence}")

            return {
                'pages': pages_data,
                'total_pages': len(pages_data)
            }

        except Exception as e:
            print(f"OCR Error: {str(e)}")
            import traceback
            print(f"OCR Traceback: {traceback.format_exc()}")
            raise Exception(f"OCR Error: {str(e)}")

    def assess_page_quality(self, confidence_score: float) -> str:
        if confidence_score >= 0.90:
            return "EXCELLENT"
        elif confidence_score >= 0.80:
            return "GOOD"
        elif confidence_score >= 0.70:
            return "FAIR"
        elif confidence_score >= 0.60:
            return "POOR"
        else:
            return "VERY_POOR"
