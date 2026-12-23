"""Run under the Playwright venv: open page headless, extract media URLs.

Usage: pw-venv/bin/python headless_extract.py <url>
Prints JSON: {"media_urls": [...], "title": "..."} or {"error": "..."}.
No account login; public pages only.
"""
import json
import os
import sys


def main():
    url = sys.argv[1]
    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:
        print(json.dumps({"error": f"playwright unavailable: {exc}"}))
        return
    media = []
    try:
        with sync_playwright() as pw:
            from urllib.parse import urlparse, unquote
            # Prefer the local forwarding proxy: Chromium cannot pass the
            # egress proxy's authenticated CONNECT tunnel directly.
            import socket
            kwargs = {"args": ["--no-sandbox"]}
            try:
                socket.create_connection(("127.0.0.1", 18080), timeout=0.5).close()
                kwargs["proxy"] = {"server": "http://127.0.0.1:18080"}
            except OSError:
                proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")
                if proxy:
                    u = urlparse(proxy)
                    pd = {"server": f"{u.scheme}://{u.hostname}:{u.port}"}
                    if u.username:
                        pd["username"] = unquote(u.username)
                        pd["password"] = unquote(u.password or "")
                    kwargs["proxy"] = pd
            browser = pw.chromium.launch(headless=True, **kwargs)
            ctx = browser.new_context(
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                           "AppleWebKit/537.36 (KHTML, like Gecko) "
                           "Chrome/131.0.0.0 Safari/537.36",
                locale="zh-CN", timezone_id="Asia/Shanghai",
                ignore_https_errors=True, viewport={"width": 1920, "height": 1080})
            page = ctx.new_page()
            page.on("response", lambda r: media.append(r.url)
                    if any(r.url.split("?")[0].endswith(ext)
                           for ext in (".mp4", ".m3u8", ".flv")) else None)
            page.goto(url, wait_until="domcontentloaded", timeout=45000)
            page.wait_for_timeout(6000)
            dom_media = page.evaluate(
                "() => Array.from(document.querySelectorAll('video'))"
                ".map(v => v.currentSrc || v.src).filter(Boolean)")
            title = page.title()
            browser.close()
        urls = list(dict.fromkeys([u for u in dom_media + media if u]))
        print(json.dumps({"media_urls": urls, "title": title}))
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"[:500]}))


if __name__ == "__main__":
    main()
