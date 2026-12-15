"""Identify the final-answer span of a Qwen scene completion."""


def scene_answer_offset(text, *, require_thinking=False):
    """Return the answer offset, or None for an invalid reasoning block."""
    stripped = text.lstrip()
    if stripped.startswith("<think>"):
        start = len(text) - len(stripped) + len("<think>")
        closing = text.find("</think>", start)
        if closing < 0 or "<think>" in text[start:closing]:
            return None
        return closing + len("</think>")
    # Some decoders omit the opening marker when it was part of the prompt.
    if require_thinking:
        closing = text.find("</think>")
        if closing < 0 or "<think>" in text[:closing]:
            return None
        return closing + len("</think>")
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
