"""
Pattern-based structured data extraction using regex and heuristics.
Fast, deterministic alternative to LLM extraction for standardized administrative documents.
"""
import re
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class DocumentSegments:
    """Segmented document zones for targeted extraction."""
    header: str = ""
    metadata: str = ""
    body: str = ""
    footer: str = ""
    raw_text: str = ""


class PatternExtractor:
    """
    Fast pattern-based extraction for Algerian administrative documents.
    Uses regex patterns and document structure heuristics.
    Target: <1s execution time with 85-90% accuracy.
    """

    def __init__(self):
        self._init_french_patterns()
        self._init_arabic_patterns()

    def _init_french_patterns(self):
        """Initialize French regex patterns."""
        # Date patterns - must be in header (first 10 lines), not in body
        self.date_patterns = [
            # Complete dates: "Alger, le 18 novembre 2025"
            r'(?:Alger|Oran|Constantine),?\s+le\s+(\d{1,2}\s+(?:janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)\s+\d{4})',
            # With location variations
            r'([A-Z][a-zé]+,?\s+le\s+\d{1,2}\s+(?:janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)\s+\d{4})',
        ]

        # Reference patterns
        self.reference_patterns = [
            r'(?:Envoi|Réf(?:érence)?|N°|n°)\s*[:\.]?\s*([^\n]{10,80})',
            r'(?:Votre\s+(?:lettre|courrier|envoi))\s*[:\.]?\s*([^\n]{10,80})',
            r'([A-Z0-9]+/\d{4}/[A-Z0-9/]+(?:\s+du\s+\d{1,2}\s+\w+\s+\d{4})?)',
        ]

        # Objet patterns
        self.objet_patterns = [
            r'Objet\s*[:\.]?\s*([^\n]+(?:\n(?!\s*\n)[^\n]+)*)',
            r'A/S\s+(?:de\s+)?([^\n]+(?:\n(?!\s*\n)[^\n]+)*)',
        ]

        # Pieces jointes patterns
        self.pieces_jointes_patterns = [
            r'(?:Pièces?\s+jointes?|P\.J\.?|PJ)\s*[:\.]?\s*([^\n]+(?:\n\s*[-•]\s*[^\n]+)*)',
        ]

        # Copies patterns
        self.copies_patterns = [
            r'(?:Copie(?:s)?\s+(?:pour\s+)?(?:à|a)\s*[:\.]?|Pour\s+copie\s*[:\.]?)\s*([^\n]+(?:\n\s*[-•]?\s*(?:Monsieur|Madame)[^\n]+)*)',
        ]

        # Destinataire patterns (after "Monsieur")
        self.destinataire_patterns = [
            r'Monsieur\s+le\s+([^\n]+?)(?:\n|$)',
            r'Madame\s+(?:la\s+)?([^\n]+?)(?:\n|$)',
        ]

    def _init_arabic_patterns(self):
        """Initialize Arabic regex patterns for bilingual documents."""
        # Arabic objet pattern
        self.arabic_objet_pattern = r'الموضوع\s*[:\.]?\s*([^\n]+)'

        # Arabic date patterns
        self.arabic_date_patterns = [
            r'(\d{1,2}\s+[\u0600-\u06FF]+\s+\d{4})',
        ]

    def segment_document(self, text: str) -> DocumentSegments:
        """
        Segment document into zones for targeted extraction.

        Structure of Algerian administrative documents:
        1. Header: Ministry/Department names + sender/recipient (until Objet)
        2. Metadata: Objet + Références (until blank line)
        3. Body: Main content (paragraph starting with capital letter)
        4. Footer: Everything after "Le Secrétaire Général" or first "- M."
        """
        lines = text.split('\n')
        segments = DocumentSegments(raw_text=text)

        # Find key markers
        objet_line = -1
        references_end = -1
        body_start_line = -1
        footer_start = -1

        for i, line in enumerate(lines):
            line_stripped = line.strip()
            line_lower = line_stripped.lower()

            # 1. Find Objet marker (metadata starts)
            if objet_line == -1 and ('objet' in line_lower or 'الموضوع' in line):
                objet_line = i
                continue

            # 2. Find end of references (blank line after references section)
            if objet_line != -1 and references_end == -1:
                # If we're past objet and hit a blank line, that's the end of metadata
                if not line_stripped and i > objet_line + 1:
                    references_end = i
                    continue

            # 3. Find body start (first paragraph line after blank line)
            if references_end != -1 and body_start_line == -1:
                # Look for first substantial line (starts with capital, >40 chars)
                if line_stripped and len(line_stripped) > 40:
                    if line_stripped[0].isupper() or line_stripped.startswith(('F', 'D', 'J', 'A', 'P')):
                        body_start_line = i
                        continue

            # 4. Find footer start (signature line or first copy line)
            if body_start_line != -1 and footer_start == -1:
                # Signature line
                if re.match(r'^Le\s+(?:Secrétaire|Directeur)\s+(?:Général|Central)', line_stripped, re.IGNORECASE):
                    footer_start = i
                    break
                # Or first copy line
                elif line_stripped.startswith('- M.') or line_stripped.startswith('- السيد'):
                    footer_start = i
                    break

        # Build segments
        if objet_line > 0:
            segments.header = '\n'.join(lines[:objet_line])

            if references_end > objet_line:
                segments.metadata = '\n'.join(lines[objet_line:references_end])
            else:
                segments.metadata = '\n'.join(lines[objet_line:objet_line + 5])
                references_end = objet_line + 5

            if body_start_line > references_end:
                if footer_start > body_start_line:
                    segments.body = '\n'.join(lines[body_start_line:footer_start])
                    segments.footer = '\n'.join(lines[footer_start:])
                else:
                    # No footer found, look for it manually
                    # Find "Le Secrétaire" in remaining text
                    for j in range(body_start_line, len(lines)):
                        if re.match(r'^Le\s+(?:Secrétaire|Directeur)', lines[j].strip(), re.IGNORECASE):
                            segments.body = '\n'.join(lines[body_start_line:j])
                            segments.footer = '\n'.join(lines[j:])
                            break
                    else:
                        segments.body = '\n'.join(lines[body_start_line:])
            else:
                # Fallback
                segments.body = '\n'.join(lines[references_end + 1:])
        else:
            # Fallback: couldn't identify structure
            segments.header = '\n'.join(lines[:20])
            segments.metadata = '\n'.join(lines[20:30])
            segments.body = '\n'.join(lines[30:])

        return segments

    def extract_expediteur(self, header: str) -> Optional[str]:
        """
        Extract expediteur (sender) from header.
        Rule: Title line before "Monsieur" (e.g., "Le Secrétaire Général", "Le Directeur Central").
        """
        if not header.strip():
            return None

        lines = [line.strip() for line in header.split('\n') if line.strip()]

        # Look for sender title patterns (before "Monsieur")
        sender_patterns = [
            r'(?:Le|La)\s+(?:Secrétaire\s+Général(?:e)?|Directeur(?:rice)?\s+Central(?:e)?|Chef|Ministre)',
            r'(?:LE|LA)\s+(?:SECRÉTAIRE|DIRECTEUR|CHEF)',
        ]

        # Find "Monsieur" line first
        monsieur_index = -1
        for i, line in enumerate(lines):
            if line.lower().startswith('monsieur'):
                monsieur_index = i
                break

        # Search backwards from "Monsieur" for sender title
        if monsieur_index > 0:
            search_lines = lines[max(0, monsieur_index - 10):monsieur_index]
            for pattern in sender_patterns:
                for line in reversed(search_lines):
                    match = re.search(pattern, line, re.IGNORECASE)
                    if match:
                        return match.group(0).strip()

        # Fallback: look for these patterns anywhere in header
        for pattern in sender_patterns:
            for line in reversed(lines[-15:]):
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    return match.group(0).strip()

        # Last resort: look for department/direction patterns
        department_patterns = [
            r'(?:Direction|Département)\s+(?:Central(?:e)?|Général(?:e)?)\s+(?:du|de\s+la|des)\s+[^\n]+',
        ]

        for pattern in department_patterns:
            for line in reversed(lines[-10:]):
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    expediteur = match.group(0).strip()
                    expediteur = re.sub(r"(\w)'([a-z])", r"\1'\2", expediteur)
                    return expediteur

        return None

    def extract_destinataire(self, header: str, metadata: str) -> Optional[str]:
        """
        Extract destinataire (recipient) after "Monsieur" or "Madame".
        Should capture full title including next lines until we hit Objet or blank line.
        """
        combined = header + '\n' + metadata
        lines = combined.split('\n')

        # Find "Monsieur" or "Madame" line
        for i, line in enumerate(lines):
            line_stripped = line.strip()

            if line_stripped.lower().startswith('monsieur') or line_stripped.lower().startswith('madame'):
                # Extract the rest of this line
                match = re.match(r'(Monsieur|Madame)\s+(?:le|la)?\s*(.+)', line_stripped, re.IGNORECASE)

                if match:
                    title_parts = [match.group(2).strip()]

                    # Collect following lines until we hit Objet, blank line, or another section
                    for j in range(i + 1, min(i + 5, len(lines))):  # Look ahead max 5 lines
                        next_line = lines[j].strip()

                        # Stop conditions
                        if not next_line:  # Blank line
                            break
                        if any(stop in next_line.lower() for stop in ['objet', 'référence', 'envoi']):
                            break

                        # Continue if line starts with lowercase or "du/de/des/et"
                        if next_line and (next_line[0].islower() or next_line.startswith(('du ', 'de ', 'des ', "d'", 'et '))):
                            title_parts.append(next_line)
                        else:
                            break

                    # Combine all parts
                    title_full = ' '.join(title_parts)

                    # Clean up
                    title_full = re.sub(r'\s+', ' ', title_full)
                    title_full = re.sub(r"(\w)'([a-z])", r"\1'\2", title_full)  # Fix apostrophes

                    # Prepend "le/la" if not already there
                    if 'monsieur le' in line_stripped.lower():
                        return f"le {title_full}"
                    elif 'madame la' in line_stripped.lower():
                        return f"la {title_full}"
                    else:
                        return title_full

        return None

    def extract_date(self, header: str, metadata: str) -> Optional[str]:
        """
        Extract complete date from header only (not body). Return null if date is incomplete.
        """
        # Only search in first 10 lines of header (where date typically appears)
        header_lines = header.split('\n')[:10]
        header_text = '\n'.join(header_lines)

        for pattern in self.date_patterns:
            match = re.search(pattern, header_text, re.IGNORECASE)
            if match:
                date_str = match.group(1) if match.lastindex else match.group(0)
                date_str = date_str.strip()

                # Clean up: remove line breaks within date
                date_str = re.sub(r'\s*\n\s*', ' ', date_str)

                # Validate: reject abbreviated months (NOV, DEC, etc.)
                if re.search(r'\b[A-Z]{3}\b', date_str):
                    return None

                # Validate: must have full month name and day number
                month_names = ['janvier', 'février', 'mars', 'avril', 'mai', 'juin',
                               'juillet', 'août', 'septembre', 'octobre', 'novembre', 'décembre']
                if any(month in date_str.lower() for month in month_names) and re.search(r'\d{1,2}', date_str):
                    # Ensure it starts with location
                    if not re.match(r'^[A-Z]', date_str):
                        # Prepend location if missing
                        date_str = f"Alger, le {date_str}"
                    return date_str

        # Try Arabic dates in metadata
        for pattern in self.arabic_date_patterns:
            match = re.search(pattern, metadata)
            if match:
                return match.group(1).strip()

        return None

    def extract_objet(self, metadata: str) -> Optional[str]:
        """Extract objet (subject) from metadata section."""
        # Try French patterns
        for pattern in self.objet_patterns:
            match = re.search(pattern, metadata, re.MULTILINE | re.IGNORECASE)
            if match:
                objet = match.group(1).strip()
                # Clean up: join multi-line objet
                objet = re.sub(r'\n\s*', ' ', objet)
                objet = re.sub(r'\s+', ' ', objet)
                return objet

        # Try Arabic pattern
        match = re.search(self.arabic_objet_pattern, metadata)
        if match:
            return match.group(1).strip()

        return None

    def extract_references(self, metadata: str) -> List[str]:
        """Extract all references as an array, avoiding duplicates."""
        references = []
        seen_numbers = set()  # Track just the reference numbers (without prefix)

        # More specific patterns for references
        specific_patterns = [
            # Pattern: "V/Envoi n° 4356/2025/SG/MDN/D4 du 27 octobre 2025"
            r'(?:V/Envoi|M/Envoi|Envoi|Réf(?:érence)?)\s+n°\s*([A-Z0-9/]+(?:\s+du\s+\d{1,2}\s+\w+\s+\d{4})?)',
            # Pattern: "4356/2025/SG/MDN/D4 du 27 octobre 2025" (standalone)
            r'(?<![A-Za-z])([A-Z0-9]+/\d{4}/[A-Z0-9/]+(?:\s+du\s+\d{1,2}\s+\w+\s+\d{4})?)',
        ]

        for pattern in specific_patterns:
            matches = re.finditer(pattern, metadata, re.IGNORECASE | re.MULTILINE)
            for match in matches:
                ref = match.group(1).strip()

                # Clean up
                ref = re.sub(r'\s+', ' ', ref)
                ref = re.sub(r'^[:\-;\s]+', '', ref)  # Remove leading punctuation
                ref = re.sub(r'[:\.,;]+$', '', ref)  # Remove trailing punctuation

                # Extract just the number part for deduplication
                ref_number = re.search(r'([A-Z0-9]+/\d{4}/[A-Z0-9/]+)', ref)
                if not ref_number:
                    continue

                ref_number_clean = ref_number.group(1)

                # Validate: must contain "/" and year
                if '/' in ref_number_clean and re.search(r'\d{4}', ref_number_clean):
                    # Deduplicate based on the reference number itself
                    if 10 < len(ref) < 100 and ref_number_clean not in seen_numbers:
                        # Build full reference with prefix
                        full_ref = ref
                        if not re.match(r'^(V/Envoi|M/Envoi|Envoi|Réf)', full_ref, re.IGNORECASE):
                            full_ref = f"Envoi n° {ref}"

                        references.append(full_ref)
                        seen_numbers.add(ref_number_clean)

        return references

    def extract_pieces_jointes(self, metadata: str) -> List[str]:
        """
        Extract pieces jointes as simple array of strings.
        Format: ["Un (01) Procès-Verbal", "Un (01) projet de lettre"]
        """
        pieces = []

        # Look for "Pièces-jointes" section
        pj_match = re.search(r'Pièces?[-\s]jointes?\s*[:\.]?\s*([^\n]+(?:\n\s*[-•]\s*[^\n]+)*)',
                             metadata, re.IGNORECASE | re.MULTILINE)

        if pj_match:
            pj_text = pj_match.group(1).strip()

            # Split by line breaks or bullet points
            lines = re.split(r'\n\s*[-•]?\s*', pj_text)

            for line in lines:
                line = line.strip()
                # Only keep lines that look like piece descriptions
                if line and len(line) > 5 and re.search(r'Un\s*\(\d+\)', line, re.IGNORECASE):
                    # Clean up
                    line = re.sub(r'\s+', ' ', line)
                    line = re.sub(r'^[-•]\s*', '', line)  # Remove leading bullets
                    pieces.append(line)

        # Alternative: look for inline pieces (- Un (01) ...)
        if not pieces:
            inline_matches = re.finditer(r'[-•]\s*(Un\s*\(\d+\)\s+[^\n]{10,80})', metadata, re.IGNORECASE)
            for match in inline_matches:
                piece = match.group(1).strip()
                piece = re.sub(r'\s+', ' ', piece)
                if piece not in pieces:
                    pieces.append(piece)

        return pieces

    def extract_contenu(self, body: str, metadata: str) -> str:
        """
        Extract full body content (no summarization).
        Body is already segmented properly, just clean it up.
        """
        if not body.strip():
            return ""

        # Clean up body
        body = body.strip()

        # Remove "--- Page N ---" markers
        body = re.sub(r'---\s*Page\s+\d+\s*---\n?', '', body)

        # Remove Arabic header repetitions from page 2
        body = re.sub(r'الجمهورية\s+الجزائرية.*?\n', '', body)
        body = re.sub(r'الدفاع\s+الوطني.*?\n', '', body)
        body = re.sub(r'الا\s*مين\s+العام.*?\n', '', body)
        body = re.sub(r'\d+\s+رقم\s+دو/د\d+.*?\n', '', body)  # Reference number line in Arabic

        # Clean up excessive whitespace
        body = re.sub(r'\n{3,}', '\n\n', body)
        body = re.sub(r' {2,}', ' ', body)

        return body.strip()

    def extract_copies_a(self, footer: str, full_text: str) -> List[str]:
        """Extract copy recipients as array from French or Arabic sections."""
        copies = []

        # Try French section - look in footer which contains copies
        # Pattern: lines starting with "- M. le" that may contain multiple recipients separated by ";"
        for line in footer.split('\n'):
            line_stripped = line.strip()

            # Match lines starting with "- M."
            if line_stripped.startswith('- M.'):
                # Remove the leading "- " first
                line_content = line_stripped[2:].strip()

                # Check if line contains multiple recipients (separated by semicolon or dash-M)
                # Split by "; - M." or just ";"
                if ';' in line_content or ' - M.' in line_content:
                    # Split by delimiters
                    parts = re.split(r'\s*;\s*-?\s*|\s+-\s+(?=M\.)', line_content)
                    for part in parts:
                        part = part.strip()
                        if part.startswith('M. le'):
                            recipient = f"Monsieur le {part[6:].strip()}"
                        elif part.startswith('M.'):
                            recipient = f"Monsieur {part[2:].strip()}"
                        else:
                            continue

                        # Clean up
                        recipient = re.sub(r'\s+', ' ', recipient)
                        recipient = re.sub(r'\s*[;\-]\s*$', '', recipient)

                        if recipient and len(recipient) > 15 and recipient not in copies:
                            copies.append(recipient)
                else:
                    # Single recipient on this line
                    if line_content.startswith('M. le'):
                        recipient = f"Monsieur le {line_content[6:].strip()}"
                    elif line_content.startswith('M.'):
                        recipient = f"Monsieur {line_content[2:].strip()}"
                    else:
                        continue

                    # Clean up
                    recipient = re.sub(r'\s+', ' ', recipient)
                    recipient = re.sub(r'\s*[;\-]\s*$', '', recipient)

                    if recipient and len(recipient) > 15 and recipient not in copies:
                        copies.append(recipient)

        # If no French copies found, try Arabic section
        if not copies:
            # Look for lines starting with "- السيد"
            arabic_pattern = r'^-\s*السيد\s+([^\n]+)'
            for line in full_text.split('\n'):
                match = re.search(arabic_pattern, line.strip())
                if match:
                    recipient_ar = match.group(1).strip()
                    # Clean up
                    recipient_ar = re.sub(r'\s+', ' ', recipient_ar)
                    recipient_ar = re.sub(r'[»،\s]*$', '', recipient_ar)  # Remove Arabic punctuation at end

                    # Only keep if it's a reasonable length (not mixed noise)
                    if 15 < len(recipient_ar) < 150:
                        # Translate to French format
                        recipient = f"Monsieur {recipient_ar}"
                        if recipient not in copies:
                            copies.append(recipient)

        return copies

    def extract_structured_data(self, ocr_text: str) -> Dict:
        """
        Main extraction method. Returns structured data matching /extract-llm format.

        Returns:
            Dictionary with extracted fields following the same schema as LLM extraction:
            - expediteur: str | null
            - destinataire: str | null
            - references: List[str]
            - date: str | null
            - objet: str | null
            - pieces_jointes: List[str]
            - copies_a: List[str]
            - contenu: str (full body text)
        """
        # Segment document
        segments = self.segment_document(ocr_text)

        # Extract all fields
        expediteur = self.extract_expediteur(segments.header)
        destinataire = self.extract_destinataire(segments.header, segments.metadata)
        date = self.extract_date(segments.header, segments.metadata)
        objet = self.extract_objet(segments.metadata)
        references = self.extract_references(segments.metadata)
        pieces_jointes = self.extract_pieces_jointes(segments.metadata)
        copies_a = self.extract_copies_a(segments.footer, ocr_text)
        contenu = self.extract_contenu(segments.body, segments.metadata)

        return {
            "expediteur": expediteur,
            "destinataire": destinataire,
            "references": references,
            "date": date,
            "objet": objet,
            "pieces_jointes": pieces_jointes,
            "copies_a": copies_a,
            "contenu": contenu
        }
