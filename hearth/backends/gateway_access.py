"""Client address policy for the shared OpenAI API."""
import ipaddress
import json

from flask import request

from hearth.storage import settings_store


def address(value):
    if not isinstance(value, str) or "%" in value:
        raise ValueError("Expected an IPv4 or IPv6 address")
    raw = value.strip()
    try:
        ip = ipaddress.ip_address(raw)
    except ValueError:
        # ipaddress rejects IPv4-mapped forms when the final dotted quad has
        # leading zeroes. Canonicalize that IPv4 component first.
        if raw.lower().startswith("::ffff:"):
            mapped = raw[7:]
            parts = mapped.split(".")
            if len(parts) == 4 and all(part.isdigit() and 0 <= int(part) <= 255 for part in parts):
                ip = ipaddress.ip_address("::ffff:" + ".".join(str(int(part)) for part in parts))
            else:
                raise
        else:
            raise
    return getattr(ip, "ipv4_mapped", None) or ip


def client_ip():
    try:
        peer = address(request.remote_addr)
        # Tailscale Serve connects over loopback and sets the source address.
        # Only local proxies are trusted. Never fall back to loopback on bad data.
        if peer.is_loopback and any(key in request.headers for key in (
                "X-Forwarded-For", "X-Forwarded-Proto", "X-Forwarded-Host")):
            peer = address(request.headers.get("X-Forwarded-For", "").split(",")[-1])
            if peer.is_loopback:
                return None
        return str(peer)
    except ValueError:
        return None


def validate(policy):
    if not isinstance(policy, dict) or policy.get("mode") not in ("all", "allowlist"):
        raise ValueError("Choose a shared API access mode.")
    if not isinstance(policy.get("ips"), list):
        raise ValueError("Provide a list of shared API client IPs.")
    ips = {}
    for index, value in enumerate(policy["ips"], 1):
        try:
            ips[str(address(value))] = None
        except ValueError:
            raise ValueError(f"Client IP #{index} must be a single IPv4 or IPv6 address.") from None
    if policy["mode"] == "allowlist" and not ips:
        raise ValueError("Add at least one client IP before restricting shared API access.")
    return {"mode": policy["mode"], "ips": list(ips)}


def load():
    raw = settings_store.get("gateway_ip_policy")
    if not raw:
        return {"mode": "all", "ips": ["127.0.0.1", "::1"]}
    try:
        return validate(json.loads(raw))
    except (ValueError, TypeError, json.JSONDecodeError):
        # A damaged or legacy setting must not break the entire Settings page.
        # Fall back to unrestricted API access while retaining local addresses.
        return {"mode": "all", "ips": ["127.0.0.1", "::1"]}


def allowed():
    policy = load()
    return policy["mode"] == "all" or client_ip() in policy["ips"]
