"""Text-only tool protocol. Model actions only address in-memory dictionary keys."""

import json


def listing(task, outputs):
    lines = ["Read-only files:", *task.inputs, "Required outputs:"]
    for name in task.deliverables:
        state = f"{len(outputs[name])} characters" if name in outputs else "missing"
        lines.append(f"{name} ({state})")
    return "\n".join(lines)


def invoke(task, outputs, text):
    """Return (observation, projected action, valid, submit)."""
    invalid = ("Invalid action. Check the tool, arguments and listed file paths.", "invalid", False, False)
    if not isinstance(text, str) or text.count("<action>") != 1 or text.count("</action>") != 1:
        return invalid
    payload = text.partition("<action>")[2].partition("</action>")[0].strip()
    try:
        call = json.loads(payload)
    except (ValueError, RecursionError):
        return invalid
    if not isinstance(call, dict):
        return invalid
    if call == {"tool": "finish"}:
        return "Submitted.", payload, True, True
    if call == {"tool": "list"}:
        return listing(task, outputs), payload, True, False
    path = call.get("path")
    if not isinstance(path, str):
        return invalid
    if call.get("tool") == "read" and call.keys() <= {"tool", "path", "offset"}:
        content = task.inputs.get(path, outputs.get(path))
        offset = call.get("offset", 0)
        if content is None or type(offset) is not int or not 0 <= offset <= len(content):
            return invalid
        end = min(len(content), offset + 2400)
        page = f"{path} [{offset}:{end} of {len(content)}]\n{content[offset:end]}"
        return page, payload, True, False
    if call.get("tool") == "write" and call.keys() <= {"tool", "path", "content", "append"}:
        content, append = call.get("content"), call.get("append", False)
        if path not in task.deliverables or not isinstance(content, str) or type(append) is not bool:
            return invalid
        if append:
            content = outputs.get(path, "") + content
        try:
            if len(content.encode("utf-8")) > 1_048_576:
                return invalid
        except UnicodeEncodeError:
            return invalid
        outputs[path] = content
        return f"Saved {path}: {len(content)} characters.", payload, True, False
    return invalid
