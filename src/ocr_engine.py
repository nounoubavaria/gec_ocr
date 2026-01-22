import pytesseract
from pdf2image import convert_from_path
from PIL import Image, ImageFilter, ImageEnhance, ImageOps
import numpy as np
from typing import Dict, List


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

                page_info = {
                    'page_number': i + 1,
                    'text': full_text
                }

                pages_data.append(page_info)
                print(f"Page {i+1}: {word_count} words, {len(text_lines)} lines")

            return {
                'pages': pages_data,
                'total_pages': len(pages_data)
            }

        except Exception as e:
            print(f"OCR Error: {str(e)}")
            import traceback
            print(f"OCR Traceback: {traceback.format_exc()}")
            raise Exception(f"OCR Error: {str(e)}")
