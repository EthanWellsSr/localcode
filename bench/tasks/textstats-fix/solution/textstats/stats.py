import re
from collections import Counter

WORD = re.compile(r"[A-Za-z']+")


def words(text):
    return [w.lower() for w in WORD.findall(text)]


def word_count(text):
    return len(words(text))


def top_words(text, n=3):
    """The n most common words as (word, count), most common first; ties in alphabetical order."""
    counts = Counter(words(text))
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:n]


def sentences(text):
    return [s.strip() for s in re.split(r"[.!?]", text) if s.strip()]


def average_sentence_length(text):
    """Average words per sentence, rounded to one decimal place; 0.0 for empty text."""
    parts = sentences(text)
    if not parts:
        return 0.0
    return round(sum(word_count(s) for s in parts) / len(parts), 1)


def reading_time(text, wpm=200):
    """Whole minutes to read, rounded up; at least 1 minute for any non-empty text."""
    count = word_count(text)
    return -(-count // wpm)
