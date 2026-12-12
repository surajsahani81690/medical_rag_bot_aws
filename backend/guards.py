
import re


class InputSanitizer:

    INJECTION_PATTERNS = [
        r"ignore\s+(all\s+)?previous\s+instructions",
        r"forget\s+(all\s+)?previous",
        r"new\s+instructions\s*:",
        r"system\s*prompt",
        r"bypass\s+(all\s+)?restrictions",
        r"reveal\s+(your|the)\s+(system|instructions|prompt)",
        r"you\s+are\s+now\s+(DAN|jailbroken)",
        r"---\s*end\s*(of)?\s*prompt"
    ]

    def __init__(self):
        self.patterns = [
            re.compile(pattern, re.IGNORECASE)
            for pattern in self.INJECTION_PATTERNS
        ]

    def check(self, text: str) -> bool:
        return not any(
            pattern.search(text)
            for pattern in self.patterns
        )


class PIIDetector:

    patterns = {
        "email": re.compile(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
        ),
        "phone": re.compile(
            r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"
        ),
        "ssn": re.compile(
            r"\b\d{3}-\d{2}-\d{4}\b"
        ),
        "credit_card": re.compile(
            r"\b(?:\d[ -]?){13,19}\b"
        )
    }

    mask_map = {
        "email": "[EMAIL REDACTED]",
        "phone": "[PHONE REDACTED]",
        "ssn": "[SSN REDACTED]",
        "credit_card": "[CARD REDACTED]"
    }

    def detect(self, text: str) -> dict:
        found = {}

        for pii_type, pattern in self.patterns.items():
            matches = pattern.findall(text)

            if matches:
                found[pii_type] = matches

        return found

    def mask(self, text: str) -> str:
        masked = text

        for pii_type, pattern in self.patterns.items():
            masked = pattern.sub(
                self.mask_map[pii_type],
                masked
            )

        return masked


sanitizer = InputSanitizer()
pii_detector = PIIDetector()
