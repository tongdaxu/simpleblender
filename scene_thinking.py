"""Identify the final-answer span of a Qwen scene completion."""


def scene_answer_offset(text):
    """Return the answer's character offset, or None for unfinished thinking."""
    stripped = text.lstrip()
    if stripped.startswith("<think>"):
        closing = text.find("</think>", len(text) - len(stripped) + len("<think>"))
        return None if closing < 0 else closing + len("</think>")
    # Some decoders omit the opening marker when it was part of the prompt.
    offset = 0
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith("</think>"):
            return offset + line.index("</think>") + len("</think>")
        offset += len(line)
    return 0


def scene_answer(text):
    """Keep reasoning for policy training and pass only the answer to Blender."""
    offset = scene_answer_offset(text)
    return "" if offset is None else text[offset:].strip()
