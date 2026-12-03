"""Keep tool-call names inside the tools the client actually offered.

Live gap (Inkling 2 Mini model test, file-edit-contract): the request offered only
`edit`, but the model returned a `bash` call. OpenCode rejects unknown tool names, so
the turn fails. Names are normalized (case, quotes, known shell aliases); a call whose
name cannot be mapped to an offered tool is dropped, and a turn left with no calls
ends with finish_reason "stop" instead of promising tool calls that never arrive.
"""

_ALIASES = {
    'bash': ('shell', 'bash'),
    'shell': ('bash', 'shell'),
    'execute': ('shell', 'bash'),
}


def offered_names(body):
    names = set()
    for tool in (body or {}).get('tools') or []:
        fn = tool.get('function') if isinstance(tool, dict) else None
        name = (fn or {}).get('name') if isinstance(fn, dict) else None
        if isinstance(name, str) and name:
            names.add(name)
    return names


def canonical_name(name, allowed):
    """The offered tool name this call maps to, or None when nothing offered fits."""
    if not isinstance(name, str):
        return None
    if name in allowed:
        return name
    cleaned = name.strip().strip('"\'').lower()
    if cleaned in allowed:
        return cleaned
    for candidate in _ALIASES.get(cleaned, ()):
        if candidate in allowed:
            return candidate
    return None


def repair_completion(payload, body):
    allowed = offered_names(body)
    if not allowed:
        return False
    changed = False
    for choice in (payload or {}).get('choices') or []:
        message = choice.get('message') or {}
        calls = message.get('tool_calls')
        if not calls:
            continue
        kept = []
        for call in calls:
            fn = call.get('function') or {}
            name = canonical_name(fn.get('name'), allowed)
            if name is None:
                changed = True
                continue
            if name != fn.get('name'):
                fn['name'] = name
                changed = True
            kept.append(call)
        if len(kept) != len(calls):
            changed = True
            if kept:
                message['tool_calls'] = kept
            else:
                message.pop('tool_calls', None)
                if choice.get('finish_reason') == 'tool_calls':
                    choice['finish_reason'] = 'stop'
    return changed


def repair_sse(lines, body):
    """Rename aliased tool calls in an SSE tool stream and drop unmappable ones.

    Names arrive in the first fragment of each call, so each call index is resolved once
    and its later fragments are dropped with it.
    """
    import json

    allowed = offered_names(body)
    if not allowed:
        return lines
    dropped = set()
    kept_any = set()
    resolved = {}
    events = []
    for line in lines:
        if not line.startswith(b'data: '):
            events.append(None)
            continue
        try:
            event = json.loads(line[6:])
        except ValueError:
            events.append(None)
            continue
        events.append(event)
        for choice in event.get('choices') or []:
            ci = choice.get('index', 0)
            for call in (choice.get('delta') or {}).get('tool_calls') or []:
                key = (ci, call.get('index', 0))
                fn = call.get('function') or {}
                if key not in resolved and fn.get('name'):
                    resolved[key] = canonical_name(fn['name'], allowed)
                if key in resolved and resolved[key] is None:
                    dropped.add(key)
                elif key in resolved:
                    kept_any.add(ci)
    if not dropped:
        out = []
        for line, event in zip(lines, events):
            if event is not None and _renamed(event, resolved):
                out.append(b'data: ' + json.dumps(event, separators=(',', ':')).encode() + b'\n')
            else:
                out.append(line)
        return out
    out = []
    for line, event in zip(lines, events):
        if event is None:
            out.append(line)
            continue
        for choice in event.get('choices') or []:
            ci = choice.get('index', 0)
            delta = choice.get('delta') or {}
            if delta.get('tool_calls'):
                delta['tool_calls'] = [c for c in delta['tool_calls'] if (ci, c.get('index', 0)) not in dropped]
                for call in delta['tool_calls']:
                    fn = call.get('function') or {}
                    name = resolved.get((ci, call.get('index', 0)))
                    if fn.get('name') and name:
                        fn['name'] = name
                if not delta['tool_calls']:
                    delta.pop('tool_calls', None)
            if choice.get('finish_reason') == 'tool_calls' and ci not in kept_any:
                choice['finish_reason'] = 'stop'
        out.append(b'data: ' + json.dumps(event, separators=(',', ':')).encode() + b'\n')
    return out


def _renamed(event, resolved):
    changed = False
    for choice in event.get('choices') or []:
        ci = choice.get('index', 0)
        for call in (choice.get('delta') or {}).get('tool_calls') or []:
            fn = call.get('function') or {}
            name = resolved.get((ci, call.get('index', 0)))
            if fn.get('name') and name and name != fn['name']:
                fn['name'] = name
                changed = True
    return changed
