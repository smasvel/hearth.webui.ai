"""Authenticated, request-scoped OpenAI chat routing for Hearth."""
import concurrent.futures
import re
import secrets

import requests
from flask import Response, jsonify, request

from hearth.backends import gateway_access
from hearth.core import help_data
from hearth.storage import database

ALIAS = "hearth/auto"


def recent_loads():
    with database.connect() as conn:
        rows = conn.execute(
            "SELECT backend, model_id FROM model_load_events WHERE event = 'load' "
            "AND status = 'ok' ORDER BY id DESC LIMIT 100"
        ).fetchall()
    return [(r["backend"], r["model_id"].casefold()) for r in rows]


def active_target(clients):
    try:
        recent = recent_loads()
    except Exception:
        recent = []

    def loaded(name):
        try:
            client = clients[name]
            inventory = client.list_models_or_local if name == "lmstudio" else client.list_models
            return [(name, m["id"]) for m in inventory()
                    if m.get("id") and m.get("state") == "loaded"
                    and m.get("loadable") is not False and m.get("type") not in help_data._NON_CHAT]
        except Exception:
            return []

    # Check the latest selection first. Hosted catalogs mark every entry loaded,
    # so never include them in automatic failover.
    candidates = []
    first = recent[0][0] if recent else None
    if first in clients:
        candidates = loaded(first)
        for name, mid in candidates:
            if (name, mid.casefold()) == recent[0]:
                return {"backend": name, "id": mid}
        if first == "opencode":
            candidates = []
    others = [name for name in clients if name not in (first, "opencode")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for group in pool.map(loaded, others):
            candidates.extend(group)
    by_key = {(name, mid.casefold()): (name, mid) for name, mid in candidates}
    if not candidates:
        return None
    name, mid = next((by_key[k] for k in recent if k in by_key), candidates[0])
    return {"backend": name, "id": mid}


def error(message, status):
    return jsonify(error={"message": message, "type": "invalid_request_error" if status < 500
                          else "server_error", "code": status}), status


def handle(clients, connection):
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    if not (scheme.lower() == "bearer" and token and token.isascii() and any(
            key and secrets.compare_digest(token, key)
            for key in help_data.parse_caddyfile()["tokens"].values())):
        return error("A valid Hearth client API key is required.", 401)
    try:
        if not gateway_access.allowed():
            return error("This client IP is not allowed to use the shared API.", 403)
    except Exception:
        return error("Shared API access policy unavailable.", 503)
    if request.method == "POST":
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
            return error("Provide a nonempty messages array.", 400)
        # OpenCode removes the provider prefix from hearth/auto.
        if body.get("model", ALIAS) not in (ALIAS, "auto"):
            return error(f"Use {ALIAS} for automatic routing.", 400)
    target = active_target(clients)
    if request.method != "POST":
        models = [{"id": ALIAS, "object": "model", "created": 0, "owned_by": "hearth",
                   "backend": target["backend"], "active_model": target["id"]}] if target else []
        response = jsonify(object="list", data=models)
        response.headers["Cache-Control"] = "no-store"
        return response
    if not target:
        return error("No chat model is active. Load a model in Hearth.", 503)
    label = request.headers.get("X-Hearth-Client", "")
    if not re.fullmatch("[a-z0-9][a-z0-9_-]{0,47}", label):
        label = "lan"
    try:
        url, model, headers = connection(target, label)
        upstream = requests.post(url, json={**body, "model": model}, headers=headers,
                                 stream=True, timeout=(10, 900), allow_redirects=False)
    except Exception:
        return error("Could not reach the selected Hearth backend.", 502)
    if 300 <= upstream.status_code < 400:
        upstream.close()
        return error("Unexpected backend redirect.", 502)
    response = Response(upstream.iter_content(chunk_size=None), status=upstream.status_code,
                        content_type=upstream.headers.get("Content-Type", "application/json"))
    response.call_on_close(upstream.close)
    response.headers.update({"X-Hearth-Backend": target["backend"], "Cache-Control": "no-store",
                             "X-Accel-Buffering": "no"})
    return response
