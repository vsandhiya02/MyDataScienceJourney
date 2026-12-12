import re


# Only approved shorthand terms.
# Do not add business identifiers here.
ABBREVIATIONS = {
    "cal": "calculate",
    "calc": "calculate",
    "val": "value",
    "inv": "inventory",
    "stk": "stock",
    "chk": "check",
    "qty": "quantity",
    "pls": "please",
    "prod": "product",
}


def normalize_query(query: str) -> str:
    """
    Expand approved shorthand while preserving
    original business identifiers and product names.
    """

    def replace_word(match):
        word = match.group(0)

        replacement = ABBREVIATIONS.get(word.lower())

        if replacement is None:
            return word

        return replacement

    # Replace complete words only, not substrings.
    normalized = re.sub(
        r"\b[A-Za-z]+\b",
        replace_word,
        query,
    )

    # Normalize repeated whitespace.
    normalized = " ".join(normalized.split())

    return normalized