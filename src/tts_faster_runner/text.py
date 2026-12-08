import re
import unicodedata

from .messages import Text

# Letters of alphabets that separate words with spaces: Latin with its accented forms, Greek and Cyrillic.
# Han, kana and other scripts without spaces are left out, or a whole sentence would count as one word.
LETTER = "A-Za-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u024F\u0370-\u03FF\u0400-\u04FF"
PROTECTED = re.compile(
    r"https?://[^\s<>'“”《》，。！？；、）]+"
    r"|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"|(?i:\b(?:Mr|Mrs|Ms|Dr|Prof|e\.g|i\.e)\.)"
    r"|[A-Za-z0-9]+(?:(?:[.\-:/][A-Za-z0-9]+)+)"
    r"|\d+(?:[，,]\d{3})+(?:\.\d+)?"
    rf"|[{LETTER}]+(?:['’-][{LETTER}]+)*"
)
STRONG = set("。！？.!?…")
CLAUSE = set("；;：:，,、")
CLOSERS = set('”’」』）》】"\'）')


def plan_text(text, limit):
    """Prefer natural breaks while keeping protected spans and punctuation."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text or not any(ch.isalnum() for ch in text):
        raise ValueError(Text("error.textEmpty"))
    blocked = bytearray(len(text) + 1)
    for match in PROTECTED.finditer(text):
        if match.end() - match.start() > limit:
            raise ValueError(Text("error.textSpanTooLong"))
        blocked[match.start() + 1:match.end()] = b"\x01" * (match.end() - match.start() - 1)
    segments = []
    start = 0
    while start < len(text):
        end = min(len(text), start + limit)
        if end < len(text):
            choices = [[], [], [], [], []]
            for pos in range(start + 1, end + 1):
                if blocked[pos] or text[pos] in CLOSERS or text[pos] in STRONG:
                    continue
                previous = pos - 1
                while previous > start and text[previous] in CLOSERS:
                    previous -= 1
                mark = text[previous]
                rank = (0 if mark == "\n" and previous and text[previous - 1] == "\n"
                        else 1 if mark in STRONG or mark == "\n"
                        else 2 if mark in CLAUSE else 3 if mark.isspace() else 4)
                choices[rank].append(pos)
            candidates = [options for options in choices[:4] if options and options[-1] - start >= limit // 3]
            fallback = next((options for options in reversed(choices) if options), ())
            if not candidates and not fallback:
                # The only viable cut may be next to punctuation or a closing quote.
                fallback = [pos for pos in range(start + 1, end + 1) if not blocked[pos]]
            end = (candidates[0] if candidates else fallback)[-1]
        segment = text[start:end].strip()
        if segment:
            segments.append(segment)
        start = end
    return segments
