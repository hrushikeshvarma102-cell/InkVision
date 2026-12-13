import re


def correct_text(text):

    if not text or not text.strip():
        return ""

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Remove spaces before punctuation
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)

    # Capitalize standalone 'i'
    text = re.sub(r"\bi\b", "I", text)

    # Capitalize sentence beginnings
    text = re.sub(
        r"(^|[.!?]\s+)([a-z])",
        lambda m: m.group(1) + m.group(2).upper(),
        text
    )

    # Add ending punctuation
    if text[-1] not in ".!?":
        text += "."

    return text


if __name__ == "__main__":

    sample = "hello   world . i am learning artificial intelligence"

    print("Original Text:", sample)
    print("Formatted Text:", correct_text(sample))
    print("Text Formatting Engine Ready!")