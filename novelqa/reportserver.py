"""Shows reports through a small server on this PC only (127.0.0.1), so buttons in the report can save to your
lists: "Keep romanized" and "Translate as…" on romanization findings add the word to your romanization list
(data/romanizations.csv) at once.

Every address carries a random secret made when the window opens, so other websites cannot reach it, and only
the folders of reports the window opened are served. A report opened from its file directly (double-click)
has no server: its buttons collect the words in a keep list you download and add with the window's button.
"""
from __future__ import annotations

import json
import mimetypes
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from .romanlist import RomanList


class ReportServer:
    def __init__(self, roman_path: Path | str | None = None, log=None):
        self.token = secrets.token_urlsafe(18)
        self.folders: dict[str, Path] = {}
        self.roman_path = roman_path
        self.log = log
        self.lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                server._get(self)

            def do_POST(self):
                server._post(self)

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def url_for(self, path: Path | str) -> str:
        """The address that shows this file (its folder becomes reachable)."""
        path = Path(path).resolve()
        fid = next((k for k, v in self.folders.items() if v == path.parent), None)
        if fid is None:
            fid = str(len(self.folders) + 1)
            self.folders[fid] = path.parent
        return f"http://127.0.0.1:{self.port}/{self.token}/{fid}/{path.name}"

    def close(self) -> None:
        self.httpd.shutdown()

    # ---- requests
    def _parts(self, h) -> list[str] | None:
        parts = unquote(h.path.split("?", 1)[0]).split("/")[1:]
        if not parts or not secrets.compare_digest(parts[0], self.token):
            h.send_error(404)
            return None
        return parts[1:]

    def _send(self, h, code: int, body: bytes, ctype: str) -> None:
        h.send_response(code)
        h.send_header("Content-Type", ctype)
        h.send_header("Content-Length", str(len(body)))
        h.send_header("Cache-Control", "no-store")
        h.end_headers()
        h.wfile.write(body)

    def _get(self, h) -> None:
        parts = self._parts(h)
        if parts is None:
            return
        folder = self.folders.get(parts[0]) if parts else None
        if folder is None or len(parts) < 2:
            h.send_error(404)
            return
        target = (folder / "/".join(parts[1:])).resolve()
        if folder not in target.parents or not target.is_file():
            h.send_error(404)
            return
        body = target.read_bytes()
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if target.suffix.lower() in (".html", ".htm"):
            hook = (f'<script>window.NOVELQA_API="/{self.token}/keep";</script>').encode()
            body = body.replace(b"</head>", hook + b"</head>", 1)
            ctype = "text/html; charset=utf-8"
        self._send(h, 200, body, ctype)

    def _post(self, h) -> None:
        parts = self._parts(h)
        if parts is None:
            return
        if parts != ["keep"]:
            h.send_error(404)
            return
        try:
            data = json.loads(h.rfile.read(min(int(h.headers.get("Content-Length") or 0), 65536)) or b"{}")
            word = str(data.get("word", "")).strip()
            policy = "translate" if data.get("policy") == "translate" else "skip"
            english = str(data.get("english", "")).strip()
            if policy == "translate" and not english:
                raise ValueError("type the English to use")
            with self.lock:
                rl = RomanList(self.roman_path)
                action = rl.upsert(word, policy, english, str(data.get("source", "")).strip(),
                                   str(data.get("language", "")).strip()[:2], str(data.get("note", "")).strip())
            what = "kept romanized" if policy == "skip" else f"translated as “{english}”"
            message = f"“{word}” {action} in {rl.path.name}: {what} from the next run on."
            if self.log:
                self.log(f"Report: {message}\n")
            self._send(h, 200, json.dumps({"ok": True, "message": message}).encode(), "application/json")
        except (ValueError, OSError) as e:
            self._send(h, 400, json.dumps({"ok": False, "message": str(e)}).encode(), "application/json")
