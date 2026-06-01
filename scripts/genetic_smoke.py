from __future__ import annotations

import sys
import time
import os
from pathlib import Path

import requests


BASE = os.environ.get("GENETIC_CHARACTER_STUDIO_BASE_URL", "http://127.0.0.1:8099").rstrip("/")
SESSION_NAME = sys.argv[1] if len(sys.argv) > 1 else "codex-smoke"
POLL_SEC = 10
TIMEOUT_SEC = 20 * 60


def main() -> int:
    session = requests.post(f"{BASE}/api/sessions", json={"name": SESSION_NAME}, timeout=30).json()
    session_id = session["id"]
    requests.post(f"{BASE}/api/sessions/{session_id}/generate", json={}, timeout=30).raise_for_status()

    deadline = time.time() + TIMEOUT_SEC
    while time.time() < deadline:
        state = requests.get(f"{BASE}/api/sessions/{session_id}", timeout=30).json()
        if state["status"] == "error":
            raise SystemExit(state.get("last_error") or "session error")
        if state["status"] == "awaiting_selection":
            current = state["current_round"] or {}
            candidates = current.get("candidates", [])
            if len(candidates) != 3:
                raise SystemExit(f"expected 3 candidates, got {len(candidates)}")
            for cand in candidates:
                url = f"{BASE}/api/sessions/{session_id}/assets/{cand['id']}.png"
                r = requests.get(url, timeout=30)
                r.raise_for_status()
                if "image/png" not in r.headers.get("content-type", ""):
                    raise SystemExit(f"not png: {url}")
            print(session_id)
            return 0
        time.sleep(POLL_SEC)

    raise SystemExit("timeout")


if __name__ == "__main__":
    raise SystemExit(main())
