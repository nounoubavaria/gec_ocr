"""
Dynamic text correction module using dictionary-based spell checking
and heuristic noise detection.
"""
import re
from typing import List, Set, Tuple, Optional
from pathlib import Path


class TextCorrector:
    """
    Intelligent text corrector that uses:
    1. French dictionary for spell checking
    2. Heuristics for noise detection
    3. Pattern-based corrections for common OCR errors
    """

    def __init__(self):
        self.french_words: Set[str] = set()
        self.common_corrections: dict = {}
        self._load_french_dictionary()
        self._init_common_corrections()

    def _load_french_dictionary(self):
        """
        Load French dictionary from system or bundled file.
        Falls back to a minimal built-in dictionary if not available.
        """
        # Try system dictionaries first
        dict_paths = [
            '/usr/share/dict/french',
            '/usr/share/hunspell/fr_FR.dic',
            '/usr/share/myspell/fr_FR.dic',
        ]

        for path in dict_paths:
            if Path(path).exists():
                try:
                    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                        for line in f:
                            word = line.strip().split('/')[0].lower()
                            if len(word) >= 2:
                                self.french_words.add(word)
                    print(f"Loaded {len(self.french_words)} French words from {path}")
                    return
                except Exception as e:
                    print(f"Error loading dictionary from {path}: {e}")

        # Fallback: minimal administrative French vocabulary
        self._load_minimal_dictionary()

    def _load_minimal_dictionary(self):
        """Load minimal dictionary for administrative documents."""
        admin_words = {
            # Common administrative words
            'ministère', 'ministre', 'défense', 'nationale', 'république',
            'algérienne', 'démocratique', 'populaire', 'secrétaire', 'général',
            'directeur', 'central', 'numérique', 'systèmes', 'information',
            'objet', 'référence', 'références', 'migration', 'protocole',
            'internet', 'version', 'envoi', 'novembre', 'octobre', 'septembre',
            'décembre', 'janvier', 'février', 'mars', 'avril', 'mai', 'juin',
            'juillet', 'août', 'faisant', 'suite', 'votre', 'relatif', 'travaux',
            'réunion', 'tenue', 'siège', 'poste', 'télécommunications',
            'consacrés', 'mise', 'œuvre', 'honneur', 'informer', 'proposition',
            'organiser', 'séance', 'concertation', 'regroupant', 'représentants',
            'structures', 'concernées', 'effet', 'élaborer', 'recommandations',
            'rapportant', 'transmettre', 'département', 'ministériel', 'soulève',
            'objection', 'titre', 'demandé', 'vouloir', 'prendre', 'dispositions',
            'nécessaires', 'organisation', 'niveau', 'direction', 'participeront',
            'autres', 'ainsi', 'copie', 'armée', 'délégué', 'auprès', 'chef',
            'état', 'major', 'populaire', 'intérim', 'monsieur', 'madame',
            # Common verbs
            'avoir', 'être', 'faire', 'dire', 'pouvoir', 'aller', 'voir',
            'venir', 'devoir', 'prendre', 'trouver', 'donner', 'falloir',
            # Articles and prepositions
            'le', 'la', 'les', 'un', 'une', 'des', 'du', 'de', 'à', 'au',
            'aux', 'en', 'dans', 'sur', 'sous', 'avec', 'sans', 'pour',
            'par', 'entre', 'vers', 'chez', 'depuis', 'pendant', 'avant',
            'après', 'contre', 'selon', 'malgré',
        }
        self.french_words = admin_words
        print(f"Loaded minimal dictionary with {len(self.french_words)} words")

    def _init_common_corrections(self):
        """Initialize common OCR error patterns."""
        self.common_corrections = {
            # Accent errors
            'ministere': 'ministère',
            'systemes': 'systèmes',
            'systémes': 'systèmes',
            'references': 'références',
            'reference': 'référence',
            'telecomunications': 'télécommunications',
            'telecommunications': 'télécommunications',
            'secretaire': 'secrétaire',
            'secretariat': 'secrétariat',
            'general': 'général',
            'nationale': 'nationale',
            'democratique': 'démocratique',
            'republique': 'république',
            'algerienne': 'algérienne',
            'defense': 'défense',
            'présidence': 'présidence',
            'intérim': 'intérim',
            'interim': 'intérim',
            'aupres': 'auprès',
            'auprés': 'auprès',
            # Common OCR confusions
            'l\'honneur': "l'honneur",
            'dorganiser': "d'organiser",
            'delaborer': "d'élaborer",
            'dobjectior': "d'objection",
        }

    def is_valid_word(self, word: str) -> bool:
        """Check if a word is valid (in dictionary or is a number/acronym)."""
        word_lower = word.lower()

        # Numbers are valid
        if re.match(r'^[\d\.,/\-]+$', word):
            return True

        # Acronyms (all caps, 2-10 chars) are valid
        if re.match(r'^[A-Z]{2,10}$', word):
            return True

        # Check dictionary
        if word_lower in self.french_words:
            return True

        # Words with apostrophes - check the part after
        if "'" in word:
            parts = word.split("'")
            if len(parts) == 2 and parts[1].lower() in self.french_words:
                return True

        return False

    def correct_word(self, word: str) -> str:
        """Attempt to correct a single word."""
        word_lower = word.lower()

        # Direct correction lookup
        if word_lower in self.common_corrections:
            corrected = self.common_corrections[word_lower]
            # Preserve original case
            if word[0].isupper():
                return corrected.capitalize()
            return corrected

        return word

    def calculate_line_noise_score(self, line: str) -> float:
        """
        Calculate a noise score for a line (0.0 = clean, 1.0 = noise).
        Based on multiple heuristics.
        """
        if not line.strip():
            return 0.0

        scores = []

        # 1. Ratio of valid words
        words = re.findall(r'\b\w+\b', line)
        if words:
            valid_count = sum(1 for w in words if self.is_valid_word(w))
            word_validity_score = 1.0 - (valid_count / len(words))
            scores.append(word_validity_score * 0.4)

        # 2. Isolated single characters ratio
        single_chars = len(re.findall(r'\b[a-zA-Z]\b', line))
        total_words = len(words) if words else 1
        single_char_ratio = single_chars / total_words
        scores.append(min(single_char_ratio, 1.0) * 0.3)

        # 3. Mixed script incoherence (short mixed lines are suspicious)
        has_arabic = bool(re.search(r'[\u0600-\u06FF]', line))
        has_latin = bool(re.search(r'[a-zA-Z]', line))
        if has_arabic and has_latin and len(line) < 20:
            scores.append(0.3)

        # 4. Punctuation density
        punct_count = len(re.findall(r'[^\w\s]', line))
        if len(line) > 0:
            punct_ratio = punct_count / len(line)
            if punct_ratio > 0.3:
                scores.append(0.2)

        return min(sum(scores), 1.0)

    def clean_arabic_line(self, line: str) -> str:
        """
        Clean noise from Arabic text lines intelligently.
        Removes isolated Latin words, numbers, and OCR artifacts.
        """
        # Check if line is primarily Arabic
        arabic_chars = len(re.findall(r'[\u0600-\u06FF]', line))
        total_chars = len(re.sub(r'\s', '', line))

        if total_chars == 0 or arabic_chars / total_chars < 0.3:
            return line  # Not primarily Arabic, don't modify

        # Remove isolated Latin words (1-4 chars) that are likely OCR noise
        # Keep longer words as they might be legitimate (like "Internet")
        noise_latin_pattern = r'(?<![/\w])\b[a-zA-Z]{1,4}\b(?![/\w\u0600-\u06FF])'

        # Keep common legitimate Latin in Arabic docs
        legitimate_latin = {'pdf', 'ipv4', 'ipv6', 'http', 'https', 'www', 'email', 'de', 'la', 'et'}

        def replace_latin_noise(match):
            word = match.group(0).lower()
            if word in legitimate_latin:
                return match.group(0)
            # Check if it's an acronym (all caps, 2+ chars, likely legitimate)
            if match.group(0).isupper() and len(match.group(0)) >= 2:
                return match.group(0)
            return ''

        cleaned = re.sub(noise_latin_pattern, replace_latin_noise, line)

        # Remove isolated numbers at end of lines (like 515, 79, 1)
        # These are typically page numbers or stamp noise
        cleaned = re.sub(r'\s+\d{1,3}$', '', cleaned)

        # Remove isolated 1-3 digit numbers NOT in parentheses, dates, or references
        # Preserve: (01), /25/, dates like 2025, 27 أكتوبر
        # Only remove if surrounded by spaces or Arabic text
        cleaned = re.sub(r'(?<=[\u0600-\u06FF]\s)\d{1,3}(?=\s|$)', '', cleaned)
        cleaned = re.sub(r'(?<=\s)\d{1,3}(?=\s[\u0600-\u06FF])', '', cleaned)

        # Remove Unicode control characters and zero-width markers
        cleaned = re.sub(r'[\u200b-\u200f\u202a-\u202e\u2066-\u2069\u200e\u200f]', '', cleaned)

        # Clean header noise patterns (mixed Arabic/French with numbers)
        # Pattern: Arabic word + space + number at end
        cleaned = re.sub(r'(الدفاع|الوطني|الشعبي)‎?\s*\d+\s*$', r'\1', cleaned)

        # Clean multiple spaces
        cleaned = re.sub(r' {2,}', ' ', cleaned).strip()

        return cleaned

    def is_arabic_noise_line(self, line: str) -> bool:
        """
        Detect if an Arabic line is mostly noise.
        """
        arabic_chars = len(re.findall(r'[\u0600-\u06FF]', line))

        if arabic_chars == 0:
            return False  # Not Arabic

        # Count noise indicators
        latin_words = len(re.findall(r'\b[a-zA-Z]+\b', line))
        isolated_numbers = len(re.findall(r'\b\d{1,3}\b', line))
        arabic_words = len(re.findall(r'[\u0600-\u06FF]+', line))

        # Line is noise if:
        # - More Latin words than Arabic words in short line
        # - Too many isolated numbers
        # - Very few Arabic characters
        if len(line) < 30:
            if latin_words > arabic_words:
                return True
            if isolated_numbers > arabic_words:
                return True
            if arabic_chars < 5 and (latin_words > 0 or isolated_numbers > 1):
                return True

        return False

    def is_noise_line(self, line: str, threshold: float = 0.5) -> bool:
        """Determine if a line is likely noise based on heuristics."""
        score = self.calculate_line_noise_score(line)
        return score >= threshold

    def correct_text(self, text: str) -> str:
        """
        Apply corrections to the entire text.
        """
        lines = text.split('\n')
        corrected_lines = []

        for line in lines:
            if not line.strip():
                corrected_lines.append('')
                continue

            # Skip noise lines (French/general)
            if self.is_noise_line(line):
                continue

            # Skip Arabic noise lines
            if self.is_arabic_noise_line(line):
                continue

            # Check if line contains Arabic - apply Arabic cleaning
            has_arabic = bool(re.search(r'[\u0600-\u06FF]', line))
            if has_arabic:
                line = self.clean_arabic_line(line)
                if not line.strip():
                    continue

            # Correct individual words (for non-Arabic text)
            words = line.split()
            corrected_words = []
            for word in words:
                # Extract word without punctuation
                match = re.match(r'^([^\w]*)(\w+)([^\w]*)$', word)
                if match:
                    prefix, core, suffix = match.groups()
                    corrected_core = self.correct_word(core)
                    corrected_words.append(f"{prefix}{corrected_core}{suffix}")
                else:
                    corrected_words.append(word)

            corrected_line = ' '.join(corrected_words)

            # Clean up multiple spaces
            corrected_line = re.sub(r' {2,}', ' ', corrected_line).strip()

            if corrected_line:
                corrected_lines.append(corrected_line)

        result = '\n'.join(corrected_lines)

        # Clean multiple newlines
        result = re.sub(r'\n{3,}', '\n\n', result)

        return result.strip()
