"""
AI-assisted PCB routing using the Claude API.

RouteAdvisor provides:
  rank_connections()    — optimal routing order for a connection set
  suggest_ripup()       — which connections to sacrifice when routing is stuck

Requires: pip install anthropic
          ANTHROPIC_API_KEY environment variable (or pass api_key= to RouteAdvisor)

Usage:
    from ai_advisor import RouteAdvisor
    from autorouter import KiCADAutorouter

    router = KiCADAutorouter()
    routed, failed, total = router.run_rur(advisor=RouteAdvisor(), max_attempts=100)
"""

import os
from typing import Dict, List, Optional

import anthropic

_DEFAULT_MODEL = "claude-sonnet-4-6"

# System prompt — marked ephemeral so the prompt cache retains it across calls
_SYSTEM = """\
You are an expert PCB (Printed Circuit Board) autorouter assistant helping to
maximise the number of successfully routed connections while minimising total
trace length and via count.

Routing principles you must follow:
1. Route shorter connections first: they use less board space and block fewer
   longer routes.
2. Power and ground nets (GND, VCC, VDD, VSS, PWR) are critical: route them
   early and protect them from being ripped up unless absolutely unavoidable.
3. When choosing which route to rip up to free space for another, prefer
   longer, less critical, or most-recently-added connections.  Never rip up
   a power/ground net unless no other option exists.
4. On dense boards, try to clear corridors for long routes before short ones
   close off the space.
5. Minimise total rip-up events across the entire session.
6. If the same connection fails repeatedly, it may be geometrically blocked —
   suggest ripping up more aggressively or trying a different set of blockers.\
"""


class RouteAdvisor:
    """
    Uses Claude to make intelligent PCB routing decisions.

    Both methods use tool_use for structured output and cache the system prompt
    with the ephemeral cache_control to amortise token cost across the many
    calls that occur during a 100-attempt routing session.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model:   str           = _DEFAULT_MODEL,
    ):
        self.client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY")
        )
        self.model = model

    # ── public methods ────────────────────────────────────────────────────

    def rank_connections(
        self,
        connections: List[Dict],
        board_info:  Dict,
    ) -> List[int]:
        """
        Return connection IDs in optimal routing order (highest priority first).

        connections: list of dicts — id, net, start_mm, end_mm, length_mm,
                                     attempts
        board_info:  dict — width_mm, height_mm, total_connections, total_nets,
                            pass_num, layers
        """
        prompt = _build_order_prompt(connections, board_info)

        response = self.client.messages.create(
            model       = self.model,
            max_tokens  = 4096,
            system      = _cached_system(),
            tools       = [_TOOL_ORDER],
            tool_choice = {"type": "tool", "name": "set_routing_order"},
            messages    = [{"role": "user", "content": prompt}],
        )

        for block in response.content:
            if block.type == "tool_use" and block.name == "set_routing_order":
                ordered  = block.input.get("ordered_ids", [])
                strategy = block.input.get("strategy", "")
                if strategy:
                    print(f"[AI order] {strategy}")

                valid  = {c["id"] for c in connections}
                result = [i for i in ordered if i in valid]
                # append any ids Claude omitted (safety net)
                for c in connections:
                    if c["id"] not in result:
                        result.append(c["id"])
                return result

        return [c["id"] for c in connections]   # fallback

    def suggest_ripup(
        self,
        failed_conn:    Dict,
        blocking_conns: List[Dict],
    ) -> List[int]:
        """
        Return IDs of connections to rip up so that failed_conn can be routed.

        failed_conn:    metadata dict for the connection that failed to route
        blocking_conns: metadata dicts for the connections blocking it

        Returns a subset of blocking_conns IDs.
        """
        if not blocking_conns:
            return []

        prompt = _build_ripup_prompt(failed_conn, blocking_conns)

        response = self.client.messages.create(
            model       = self.model,
            max_tokens  = 1024,
            system      = _cached_system(),
            tools       = [_TOOL_RIPUP],
            tool_choice = {"type": "tool", "name": "select_ripup"},
            messages    = [{"role": "user", "content": prompt}],
        )

        for block in response.content:
            if block.type == "tool_use" and block.name == "select_ripup":
                ids    = block.input.get("conn_ids", [])
                reason = block.input.get("reason", "")
                if reason:
                    print(f"[AI ripup] {reason}")

                valid  = {b["id"] for b in blocking_conns}
                result = [i for i in ids if i in valid]
                if not result:
                    # Claude returned nothing useful — fall back to longest blocker
                    result = [max(blocking_conns, key=lambda b: b.get("length_mm", 0))["id"]]
                return result

        return [max(blocking_conns, key=lambda b: b.get("length_mm", 0))["id"]]


# ── Prompt builders ───────────────────────────────────────────────────────────

def _build_order_prompt(connections: List[Dict], board_info: Dict) -> str:
    layers = board_info.get("layers", 2)
    lines = [
        f"Board: {board_info['width_mm']:.0f} × {board_info['height_mm']:.0f} mm, "
        f"{layers} copper layer{'s' if layers != 1 else ''}, "
        f"{board_info['total_connections']} connections across "
        f"{board_info['total_nets']} nets.",
        f"Routing pass #{board_info.get('pass_num', 0) + 1}.",
        "",
        "Connections (id | net | length_mm | start_x,y | end_x,y | attempts_so_far):",
    ]

    shown = connections[:300]
    for c in shown:
        sx, sy = c["start_mm"]
        ex, ey = c["end_mm"]
        lines.append(
            f"  [{c['id']:5d}]  {c['net']:<24s}  "
            f"{c['length_mm']:7.2f} mm  "
            f"({sx:7.2f},{sy:7.2f})→({ex:7.2f},{ey:7.2f})  "
            f"attempt={c.get('attempts', 0)}"
        )

    if len(connections) > 300:
        lines.append(f"  … and {len(connections) - 300} more.")

    lines += [
        "",
        "Return ALL connection IDs in optimal routing priority order.",
        "Connections with more failed attempts need the most attention.",
        "Briefly state your ordering strategy.",
    ]
    return "\n".join(lines)


def _build_ripup_prompt(failed: Dict, blockers: List[Dict]) -> str:
    lines = [
        f"Connection [{failed['id']}] (net={failed['net']}, "
        f"len={failed['length_mm']:.2f} mm) "
        f"has failed {failed.get('attempts', 1)} time(s) and cannot be routed.",
        "",
        "Currently routed connections that block it:",
    ]
    for b in blockers:
        lines.append(
            f"  [{b['id']:5d}]  {b['net']:<24s}  "
            f"{b['length_mm']:7.2f} mm  "
            f"(routed in attempt {b.get('attempts', 1)})"
        )
    lines += [
        "",
        "Which connection(s) should be ripped up to free space?",
        "Prefer longer or less critical routes.  Avoid power/ground nets.",
        "State a brief reason.",
    ]
    return "\n".join(lines)


def _cached_system() -> list:
    return [{"type": "text", "text": _SYSTEM, "cache_control": {"type": "ephemeral"}}]


# ── Tool schemas ──────────────────────────────────────────────────────────────

_TOOL_ORDER = {
    "name": "set_routing_order",
    "description": (
        "Set the priority order for routing PCB connections. "
        "Connections listed first are routed first."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "ordered_ids": {
                "type": "array",
                "items": {"type": "integer"},
                "description": (
                    "All connection IDs in routing priority order. "
                    "First = highest priority."
                ),
            },
            "strategy": {
                "type": "string",
                "description": "One or two sentences explaining the ordering strategy.",
            },
        },
        "required": ["ordered_ids"],
    },
}

_TOOL_RIPUP = {
    "name": "select_ripup",
    "description": "Select which already-routed connections to rip up to free space.",
    "input_schema": {
        "type": "object",
        "properties": {
            "conn_ids": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "IDs of connections to rip up (subset of blocking connections).",
            },
            "reason": {
                "type": "string",
                "description": "Brief explanation of why these connections were chosen.",
            },
        },
        "required": ["conn_ids"],
    },
}
