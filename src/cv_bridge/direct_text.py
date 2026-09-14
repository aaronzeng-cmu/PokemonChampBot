"""Conservative cleanup of rendered TMP markup; keep the raw evidence too."""
import re

FORMATTING = re.compile(r"</?(?:voffset|size|color|b|i|u|s|font|align)(?:=[^>]+)?>", re.IGNORECASE)


def plain_text(text: str) -> str:
    return FORMATTING.sub('', text).replace('\u200b', '').strip()
