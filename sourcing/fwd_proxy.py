"""Local forwarding proxy for headless Chromium.

Chromium cannot complete the egress proxy's authenticated CONNECT
tunnel directly (ERR_TUNNEL_CONNECTION_FAILED, phase 1). This tiny
forwarder listens on 127.0.0.1:18080 without auth and re-issues
CONNECT / plain HTTP to the egress proxy from the environment,
injecting its credentials server-side. Credentials are read from the
environment only and never printed or persisted.

Run: python3 -m sourcing.fwd_proxy   (or ensure_running() from adapters)
"""
import asyncio
import base64
import os
import socket
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

HOST, PORT = "127.0.0.1", 18080


def is_running(host=HOST, port=PORT, timeout=0.5):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def ensure_running(engine_dir=None):
    """Start the forwarder detached if not already listening."""
    if is_running():
        return True, "already running"
    if not (os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")):
        return False, "no egress proxy in environment"
    cwd = str(engine_dir or Path(__file__).resolve().parent.parent)
    subprocess.Popen([sys.executable, "-m", "sourcing.fwd_proxy"],
                     cwd=cwd, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
    for _ in range(20):
        if is_running():
            return True, "started"
        import time; time.sleep(0.25)
    return False, "forwarder did not come up"


async def _pipe(r, w):
    try:
        while True:
            d = await r.read(65536)
            if not d:
                break
            w.write(d)
            await w.drain()
    except Exception:
        pass
    finally:
        try:
            w.close()
        except Exception:
            pass


def _upstream():
    u = urlparse(os.environ.get("https_proxy") or os.environ["HTTPS_PROXY"])
    auth = ""
    if u.username:
        raw = f"{unquote(u.username)}:{unquote(u.password or '')}"
        auth = "Basic " + base64.b64encode(raw.encode()).decode()
    return (u.hostname, u.port), auth


async def _handle(cr, cw):
    try:
        head = await asyncio.wait_for(cr.readuntil(b"\r\n\r\n"), 15)
        line = head.split(b"\r\n")[0].decode(errors="replace")
        (uh, up), auth = _upstream()
        ur, uw = await asyncio.open_connection(uh, up)
        auth_line = f"Proxy-Authorization: {auth}\r\n" if auth else ""
        if line.startswith("CONNECT"):
            target = line.split()[1]
            uw.write(f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n"
                     f"{auth_line}\r\n".encode())
            await uw.drain()
            resp = await asyncio.wait_for(ur.readuntil(b"\r\n\r\n"), 15)
            if b" 200" not in resp.split(b"\r\n")[0]:
                cw.write(resp)
                await cw.drain()
                cw.close()
                return
            cw.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            await cw.drain()
        else:
            lines = head.split(b"\r\n")
            if auth:
                lines.insert(1, f"Proxy-Authorization: {auth}".encode())
            uw.write(b"\r\n".join(lines))
            await uw.drain()
        await asyncio.gather(_pipe(cr, uw), _pipe(ur, cw))
    except Exception:
        try:
            cw.close()
        except Exception:
            pass


async def _main():
    server = await asyncio.start_server(_handle, HOST, PORT)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(_main())
