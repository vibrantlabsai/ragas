import typing as t
import unicodedata


def fbeta_score(tp, fp, fn, beta=1.0):
    if tp + fp == 0:
        precision = 0
    else:
        precision = tp / (tp + fp)

    if tp + fn == 0:
        recall = 0
    else:
        recall = tp / (tp + fn)

    if precision == 0 and recall == 0:
        return 0.0

    beta_squared = beta**2
    fbeta = (
        (1 + beta_squared)
        * (precision * recall)
        / ((beta_squared * precision) + recall)
    )

    return fbeta


def _is_cjk_char(ch: str) -> bool:
    """Han ideographs and Japanese kana, which are written without spaces between words."""
    cp = ord(ch)
    return (
        0x3040 <= cp <= 0x30FF  # Hiragana, Katakana
        or 0x31F0 <= cp <= 0x31FF  # Katakana Phonetic Extensions
        or 0x3400 <= cp <= 0x4DBF  # CJK Unified Ideographs Extension A
        or 0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
        or 0xF900 <= cp <= 0xFAFF  # CJK Compatibility Ideographs
        or 0xFF66 <= cp <= 0xFF9F  # Halfwidth Katakana
        or 0x20000 <= cp <= 0x3134F  # CJK Unified Ideographs Extensions B-G
    )


def _is_variation_selector(ch: str) -> bool:
    """Invisible characters that select a glyph for the previous character, e.g. the emoji form of a symbol."""
    return 0xFE00 <= ord(ch) <= 0xFE0F or 0xE0100 <= ord(ch) <= 0xE01EF


_JOINERS = "\u200c\u200d"  # zero width non-joiner, zero width joiner


class UnicodeRougeTokenizer:
    """Tokenizer for `rouge_score` that keeps words in every script.

    `rouge_score`'s default tokenizer replaces everything outside `[a-z0-9]` with
    spaces, so text in Devanagari, Arabic, Cyrillic, CJK, ... produces no tokens at
    all: identical texts score 0, and texts that share only an embedded English word
    score 1. This tokenizer normalizes text to NFC, treats letters, combining marks
    and digits of any script (plus ZWNJ/ZWJ inside a word) as word characters, splits
    CJK into single characters, and applies the Porter stemmer only to ASCII words.
    For ASCII-only text the tokens are identical to the default tokenizer's.
    """

    def __init__(self, use_stemmer: bool = True):
        from nltk.stem import porter

        self._stemmer = porter.PorterStemmer() if use_stemmer else None

    def tokenize(self, text: str) -> t.List[str]:
        tokens: t.List[str] = []
        word: t.List[str] = []
        after_cjk = False

        def flush():
            if word:
                tokens.append("".join(word))
                word.clear()

        # NFC, so that composed and decomposed spellings of the same text match
        for ch in unicodedata.normalize("NFC", text.lower()):
            category = unicodedata.category(ch)
            if _is_variation_selector(ch):
                continue
            if ch in _JOINERS or category in ("Mn", "Mc"):
                # Combining marks and ZWNJ/ZWJ (which shape how letters join in Persian and
                # Indic scripts) belong to the word they follow; after a symbol they are
                # part of an emoji, not a word
                if word and not (after_cjk and ch in _JOINERS):
                    word.append(ch)
            elif category[0] not in "LN":
                flush()
            else:
                is_cjk = _is_cjk_char(ch)
                if is_cjk or after_cjk:
                    flush()
                word.append(ch)
                after_cjk = is_cjk
        flush()

        if self._stemmer:
            # Same rule as rouge_score: only stem words longer than 3 characters
            tokens = [
                self._stemmer.stem(tok)
                if len(tok) > 3 and tok.isascii() and tok.isalnum()
                else tok
                for tok in tokens
            ]
        return tokens
