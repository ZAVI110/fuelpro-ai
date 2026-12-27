import re
from typing import Dict, List


PAKISTAN_PLATE_PATTERNS: List[re.Pattern] = [
    re.compile(r"^(ICT|LEA|LEB|LEC|LED|LEE|LEF|LEG|LEH|KHI|RIS|LHR|FSD|RWP|MUL|PWR|QTA|AJK|GB)-?\d{1,4}$"),
    re.compile(r"^[A-Z]{2,3}-?\d{2,4}$"),
    re.compile(r"^\d{2,4}-?[A-Z]{2,3}$"),
]

CHAR_CORRECTIONS = {
    "O": "0",
    "Q": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "B": "8",
}


def normalize_plate_text(raw_text: str, smart_fix: bool = True) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9-]", "", (raw_text or "").upper()).strip("-")
    if not cleaned:
        return ""
    if not smart_fix:
        return cleaned
    parts = cleaned.split("-")
    if len(parts) == 2:
        prefix, num = parts
        prefix_clean = re.sub(r"[^A-Z]", "", prefix)
        num_clean = "".join(CHAR_CORRECTIONS.get(ch, ch) for ch in num)
        return f"{prefix_clean}-{num_clean}" if prefix_clean and num_clean else cleaned
    return cleaned


def validate_pakistan_plate(plate_text: str) -> Dict[str, object]:
    normalized = normalize_plate_text(plate_text, smart_fix=True)
    if not normalized or len(normalized) < 3:
        return {
            "normalized_plate": normalized or "UNREADABLE",
            "format_status": "unverified",
            "region_hint": "Unknown",
            "is_pakistan_format": False,
        }

    region_hint = "General / Configurable"
    upper = normalized.upper()
    if upper.startswith("ICT"):
        region_hint = "Islamabad (ICT)"
    elif upper.startswith(("LE", "LHR", "RWP", "FSD", "MUL", "RIS")):
        region_hint = "Punjab / Federal"
    elif upper.startswith("KHI"):
        region_hint = "Sindh (Karachi)"
    elif upper.startswith("PWR"):
        region_hint = "Khyber Pakhtunkhwa"
    elif upper.startswith("QTA"):
        region_hint = "Balochistan"
    elif upper.startswith("AJK"):
        region_hint = "Azad Jammu & Kashmir"
    elif upper.startswith("GB"):
        region_hint = "Gilgit-Baltistan"

    matched = any(pattern.match(normalized) for pattern in PAKISTAN_PLATE_PATTERNS)
    return {
        "normalized_plate": normalized,
        "format_status": "valid_pk_format" if matched else "custom_or_unverified",
        "region_hint": region_hint,
        "is_pakistan_format": matched,
    }
