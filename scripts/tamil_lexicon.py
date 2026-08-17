"""Tamil OCR cleanup helpers backed by an external lexicon file."""
from pathlib import Path


LEXICON_FILE = Path(__file__).with_name("lexicons") / "tamil_receipts.txt"
TAMIL_START = 0x0B80
TAMIL_END = 0x0BFF


def load_lexicon(path=LEXICON_FILE):
    """Load Tamil correction words, ignoring blank lines and comments."""
    words = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                word = line.strip()
                if word and not word.startswith("#"):
                    words.append(word)
    except OSError:
        return []
    return words


TAMIL_LEXICON = load_lexicon()
TAMIL_LEX_SET = set(TAMIL_LEXICON)


def is_tamil_char(char):
    return TAMIL_START <= ord(char) <= TAMIL_END


def edit_distance(a, b, cutoff):
    if abs(len(a) - len(b)) > cutoff:
        return cutoff + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        if min(cur) > cutoff:
            return cutoff + 1
        prev = cur
    return prev[-1]


def snap_to_lexicon(word):
    """Correct a near-miss Tamil OCR word against the domain lexicon."""
    if word in TAMIL_LEX_SET:
        return word
    best, best_d = word, 99
    for lex in TAMIL_LEXICON:
        longest = max(len(word), len(lex))
        if longest <= 5:
            allow = 1
        elif longest <= 9:
            allow = 2
        else:
            allow = int(longest * 0.35)
        d = edit_distance(word, lex, allow)
        if d <= allow and d < best_d:
            best, best_d = lex, d
    return best


def normalize_mixed_text(text, keep_only_ocr_chars=False):
    """Apply Tamil lexicon correction inside mixed English/Tamil OCR text."""
    if keep_only_ocr_chars:
        text = "".join(
            c for c in text
            if ord(c) < 128 or is_tamil_char(c) or c == "₹"
        )

    words = []
    for raw in text.split():
        word = raw.strip("()[]{}|/\\.,;:!?\"'`‌‍_ ")
        tamil_only = "".join(c for c in word if is_tamil_char(c))
        if len(tamil_only) >= 3 and len(tamil_only) >= len(word) - 1:
            corrected = snap_to_lexicon(tamil_only)
            if "்்" in corrected:
                continue
            words.append(corrected)
        else:
            words.append(raw)
    return " ".join(words)


def clean_tamil(text):
    words = text.split()
    kept = []
    for w in words:
        w = w.strip("()[]{}|/\\.,;:!?\"'`‌‍_ ")
        if not w:
            continue
        tamil_only = "".join(c for c in w if is_tamil_char(c))
        tc = len(tamil_only)
        if tc < 3:
            continue
        non_tamil_non_digit = sum(
            1 for c in w
            if not is_tamil_char(c)
            and not c.isdigit()
            and not c.isspace()
        )
        digits = sum(1 for c in w if c.isdigit())
        if digits > 0 and digits >= tc:
            continue
        if non_tamil_non_digit > tc * 0.3:
            continue
        has_vowel_sign = any(0x0BBE <= ord(c) <= 0x0BCD for c in tamil_only)
        has_consonant = any(0x0B95 <= ord(c) <= 0x0BB9 for c in tamil_only)
        if not (has_vowel_sign and has_consonant):
            continue
        if len(set(tamil_only)) < 3:
            continue
        kept.append(snap_to_lexicon(tamil_only))
    return " ".join(kept) if kept else ""
