"""Local English-to-Urdu practice aid. Never replace the evaluated model output."""
import re

# Singular, plural  for common count nouns.
NOUNS = {
    "cats": ("بلی", "بلیاں"), "dogs": ("کتا", "کتے"),
    "birds": ("پرندہ", "پرندے"), "books": ("کتاب", "کتابیں"),
    "flowers": ("پھول", "پھول"), "apples": ("سیب", "سیب"),
    "horses": ("گھوڑا", "گھوڑے"), "cars": ("گاڑی", "گاڑیاں"),
    "stories": ("کہانی", "کہانیاں"), "languages": ("زبان", "زبانیں"),
}
SUBJECTS = {
    "i": ("مجھے", "میں", "ہوں", "رہا", "رہی"),
    "we": ("ہمیں", "ہم", "ہیں", "رہے", "رہی"),
    "you": ("آپ کو", "آپ", "ہیں", "رہے", "رہی"),
    "they": ("انہیں", "وہ", "ہیں", "رہے", "رہی"),
    "he": ("اسے", "وہ", "ہے", "رہا", "رہا"),
    "she": ("اسے", "وہ", "ہے", "رہی", "رہی"),
}
SKILLS = {
    "sign language": "اشاروں کی زبان", "urdu": "اردو", "english": "انگریزی",
    "french": "فرانسیسی", "arabic": "عربی", "spanish": "ہسپانوی",
    "chinese": "چینی", "german": "جرمن", "japanese": "جاپانی",
    "mathematics": "ریاضی", "math": "ریاضی", "programming": "پروگرامنگ",
}
PREFIX = re.compile(
    r"^\s*(?:\d+[.)]\s*)?(?:translate(?:\s+(?:this|the following)(?: english)?(?: sentence| phrase| text)?)?"
    r"\s+(?:in|into|to)\s+urdu|(?:اس انگریزی جملے کا )?اردو (?:میں )?ترجمہ (?:کریں|کرو))"
    r"\s*(?:[:：]|[.۔]?\s*\n)\s*(.+)$", re.I | re.S)


def reference(prompt):
    match = PREFIX.fullmatch(prompt)
    if not match:
        return None
    text = " ".join(match[1].casefold().split()).strip(" \"'“”‘’.۔")
    text = re.sub(r"^i['’]m ", "i am ", text)
    text = re.sub(r"^(we|you|they)['’]re ", r"\1 are ", text)
    parts = text.split(" ", 2)
    if len(parts) != 3 or parts[0] not in SUBJECTS:
        return None
    who, verb, obj = parts
    experiencer, subject, aux, masc, fem = SUBJECTS[who]
    if verb in ("like", "likes", "love", "loves"):
        intensity = "بہت " if verb.startswith("love") else ""
        if obj in NOUNS:
            noun, copula = NOUNS[obj][1], "ہیں"
        elif obj in SKILLS:
            noun, copula = SKILLS[obj], "ہے"
        elif obj in ("tea", "coffee", "music", "rain", "milk"):
            noun = dict(tea="چائے", coffee="کافی", music="موسیقی", rain="بارش", milk="دودھ")[obj]
            copula = "ہے"
        else:
            return None
        return f"{experiencer} {noun} {intensity}پسند {copula}۔"
    if verb not in ("am", "are", "is") or " " not in obj:
        return None
    action, item = obj.split(" ", 1)
    if action in ("learning", "teaching", "speaking") and item in SKILLS:
        stem = dict(learning="سیکھ", teaching="سکھا", speaking="بول")[action]
        if action == "speaking" and item in ("math", "mathematics", "programming", "sign language"):
            return None
        phrase = SKILLS[item] + " " + stem
    elif action in ("reading", "writing") and item in ("a book", "books", "a story", "stories"):
        key = "books" if "book" in item else "stories"
        noun = "ایک " + NOUNS[key][0] if item.startswith("a ") else NOUNS[key][1]
        phrase = noun + (" پڑھ" if action == "reading" else " لکھ")
    else:
        return None
    return "\n\n".join(f"{subject} {phrase} {ending} {aux}۔" for ending in dict.fromkeys((masc, fem)))


def translation_context(prompt, enabled):
    """Use unrelated demonstrations only. Never inject the rule-based result."""
    match = PREFIX.fullmatch(prompt) if enabled else None
    if not match or not match[1].strip():
        return [{"role": "user", "content": prompt}]
    turns = []
    for source, target in [
        ("I like mangoes.", "مجھے آم پسند ہیں۔"),
        ("She is learning to swim.", "وہ تیرنا سیکھ رہی ہے۔"),
        ("The train arrived late.", "ٹرین دیر سے پہنچی۔"),
    ]:
        turns.append({"role": "user", "content": "Translate into Urdu: " + source})
        turns.append({"role": "assistant", "content": target})
    turns.append({"role": "user", "content": "Translate into Urdu: " + match[1].strip()})
    return turns
