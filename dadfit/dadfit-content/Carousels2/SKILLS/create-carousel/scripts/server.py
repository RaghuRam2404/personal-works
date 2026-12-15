"""Local preview + export server for DadFit carousels (localhost only, stdlib only).

  python server.py [--port 8765] [--open N001]

Pages
  /                 all carousels + the DadFit Dad reference picker
  /c/<folder>       one carousel: slides, image variants, prompts, export buttons, captions
  /render?c=..&i=.. one slide at 1080×1350 (what export.py screenshots)
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import re
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

sys.path.insert(0, str(Path(__file__).parent))
from common import (  # noqa: E402
    ASSETS, CAST_DIR, DAD_REF, POSTS, SKILL_DIR, VENV_PY, list_carousels, load_config, load_manifest,
    read_json, save_manifest, write_json,
)

WEB = ASSETS / "web"
SCRIPTS = SKILL_DIR / "scripts"
FOLDER_RE = re.compile(r"^N\d+-[a-z0-9-]+$")
_jobs: dict[str, subprocess.Popen] = {}
_export_lock = threading.Lock()


def safe_under(base: Path, rel: str) -> Path | None:
    p = (base / unquote(rel)).resolve()
    try:
        p.relative_to(base.resolve())
    except ValueError:
        return None
    return p if p.is_file() else None


def folder_path(name: str) -> Path | None:
    if not FOLDER_RE.match(name or ""):
        return None
    p = POSTS / name
    return p if p.is_dir() else None


def validation(cdir: Path) -> list[str]:
    try:
        out = subprocess.run([sys.executable, str(SCRIPTS / "validate.py"), str(cdir), "--json"],
                             capture_output=True, text=True, timeout=30)
        return json.loads(out.stdout or "[]")
    except Exception as e:  # keep the page usable even if the validator breaks
        return [f"validator error: {e}"]


def carousel_payload(cdir: Path) -> dict:
    exp = cdir / "export"
    files = sorted(str(p.relative_to(cdir)) for p in exp.rglob("*.png")) if exp.exists() else []
    job = _jobs.get(cdir.name)
    status = read_json(cdir / "images" / "status.json", {}) or {}
    if job is not None and job.poll() is None:
        status["running"] = True
    return {
        "folder": cdir.name,
        "script": read_json(cdir / "script.json", {}),
        "manifest": load_manifest(cdir),
        "status": status,
        "exports": files,
        "warnings": validation(cdir),
    }


class H(BaseHTTPRequestHandler):
    server_version = "DadFitCarousel/1"

    def log_message(self, fmt, *args):  # quiet
        pass

    # ---- helpers
    def send_file(self, path: Path | None):
        if not path:
            return self.send_error(404)
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, obj, code=200):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    # ---- GET
    def do_GET(self):
        u = urlparse(self.path)
        p = u.path
        if p == "/":
            return self.send_file(WEB / "index.html")
        if p.startswith("/c/"):
            return self.send_file(WEB / "carousel.html")
        if p == "/render":
            return self.send_file(WEB / "render.html")
        if p.startswith("/assets/"):
            return self.send_file(safe_under(ASSETS, p[len("/assets/"):]))
        if p.startswith("/posts/"):
            return self.send_file(safe_under(POSTS, p[len("/posts/"):]))
        if p.startswith("/cast/"):
            return self.send_file(safe_under(CAST_DIR, p[len("/cast/"):]))
        if p == "/api/carousels":
            out = []
            for d in reversed(list_carousels()):
                sc = read_json(d / "script.json", {}) or {}
                cover = next((s for s in sc.get("slides", []) if s.get("layout") == "cover"), {})
                out.append({
                    "folder": d.name, "number": sc.get("number"), "type": sc.get("type"),
                    "hook": " ".join(cover.get("lines", [])), "slides": len(sc.get("slides", [])),
                    "exported": (d / "export" / "instagram").exists(),
                })
            return self.send_json(out)
        if p.startswith("/api/carousel/"):
            cdir = folder_path(unquote(p.rsplit("/", 1)[1]))
            return self.send_json(carousel_payload(cdir)) if cdir else self.send_error(404)
        if p == "/api/cast":
            cands = sorted(x.name for x in (CAST_DIR / "candidates").glob("dad-v*.*")) if (CAST_DIR / "candidates").exists() else []
            return self.send_json({"selected": DAD_REF.exists(), "candidates": cands,
                                   "chosen_from": (read_json(CAST_DIR / "chosen.json", {}) or {}).get("from")})
        if p == "/api/config":
            return self.send_json(load_config())
        return self.send_error(404)

    # ---- POST
    def do_POST(self):
        p = urlparse(self.path).path
        try:
            b = self.body()
        except Exception:
            return self.send_json({"error": "bad json"}, 400)

        if p == "/api/cast/select":
            src = safe_under(CAST_DIR / "candidates", b.get("file", ""))
            if not src:
                return self.send_json({"error": "no such candidate"}, 404)
            from PIL import Image
            Image.open(src).convert("RGB").save(DAD_REF)
            write_json(CAST_DIR / "chosen.json", {"from": src.name})
            return self.send_json({"ok": True})

        if p == "/api/cast/generate":
            cmd = [str(VENV_PY), str(SCRIPTS / "generate_images.py"), "--dad-sheet"]
            _jobs["_cast"] = subprocess.Popen(cmd, cwd=str(SKILL_DIR), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return self.send_json({"started": True})

        cdir = folder_path(b.get("folder", ""))
        if not cdir:
            return self.send_json({"error": "unknown carousel"}, 404)

        if p == "/api/select":
            m = load_manifest(cdir)
            e = m["slides"].get(b["slide"])
            if not e:
                return self.send_json({"error": "no variants"}, 404)
            e["selected"] = max(0, min(int(b["variant"]), len(e["variants"]) - 1))
            save_manifest(cdir, m)
            return self.send_json({"ok": True})

        if p == "/api/prompt":
            sp = cdir / "script.json"
            sc = read_json(sp)
            for s in sc["slides"]:
                if s["id"] == b["slide"]:
                    s.setdefault("image", {})["prompt"] = b["prompt"].strip()
            write_json(sp, sc)
            return self.send_json({"ok": True})

        if p == "/api/regenerate":
            job = _jobs.get(cdir.name)
            if job is not None and job.poll() is None:
                return self.send_json({"error": "a generation is already running for this carousel"}, 409)
            cmd = [str(VENV_PY), str(SCRIPTS / "generate_images.py"), cdir.name,
                   "--slides", str(b["slide"]), "--variants", str(int(b.get("variants", 2)))]
            if b.get("cheap"):
                cmd.append("--cheap")
            log = (cdir / "images").resolve()
            log.mkdir(parents=True, exist_ok=True)
            _jobs[cdir.name] = subprocess.Popen(cmd, cwd=str(SKILL_DIR), stdout=open(log / "generate.log", "a"),
                                                stderr=subprocess.STDOUT)
            return self.send_json({"started": True})

        if p == "/api/export":
            target = b.get("target", "all")
            if target not in ("ig", "x", "all"):
                return self.send_json({"error": "bad target"}, 400)
            with _export_lock:
                r = subprocess.run([str(VENV_PY), str(SCRIPTS / "export.py"), cdir.name, "--target", target,
                                    "--base", f"http://127.0.0.1:{self.server.server_address[1]}"],
                                   capture_output=True, text=True, timeout=600)
            ok = r.returncode == 0
            return self.send_json({"ok": ok, "log": (r.stdout + r.stderr)[-4000:]}, 200 if ok else 500)

        if p == "/api/open":
            sub = b.get("sub", "export")
            target = (cdir / sub) if sub in ("export", "export/instagram", "export/x", "images", "") else cdir
            target.mkdir(parents=True, exist_ok=True)
            subprocess.Popen(["open", str(target)])
            return self.send_json({"ok": True})

        return self.send_json({"error": "unknown endpoint"}, 404)


def make_server(port: int) -> ThreadingHTTPServer:
    POSTS.mkdir(parents=True, exist_ok=True)
    mimetypes.add_type("font/ttf", ".ttf")
    mimetypes.add_type("image/svg+xml", ".svg")
    mimetypes.add_type("text/javascript", ".js")
    return ThreadingHTTPServer(("127.0.0.1", port), H)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=load_config()["port"])
    ap.add_argument("--open", dest="open_folder", help="open this carousel in the browser")
    a = ap.parse_args()
    srv = make_server(a.port)
    url = f"http://127.0.0.1:{a.port}/" + (f"c/{a.open_folder}" if a.open_folder else "")
    print(f"DadFit carousel server on {url}", flush=True)
    if a.open_folder is not None:
        webbrowser.open(url)
    srv.serve_forever()
