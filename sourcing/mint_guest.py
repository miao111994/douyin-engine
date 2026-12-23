"""无头浏览器铸抖音访客cookie（路线B的身份层，不登录账号）。
用法（pw-venv的python）: mint_guest.py <out.json>
只打印cookie名与长度，值只落盘（0600）。"""
import asyncio
import json
import os
import sys

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")


async def main():
    from playwright.async_api import async_playwright
    out = sys.argv[1]
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=True, proxy={"server": "http://127.0.0.1:18080"},
            args=["--no-sandbox"])
        ctx = await browser.new_context(
            user_agent=UA, locale="zh-CN", timezone_id="Asia/Shanghai",
            ignore_https_errors=True, viewport={"width": 1920, "height": 1080})
        page = await ctx.new_page()
        await page.goto("https://www.douyin.com/", wait_until="domcontentloaded",
                        timeout=60000)
        await page.wait_for_timeout(8000)
        cookies = {c["name"]: c["value"] for c in await ctx.cookies()
                   if "douyin" in c["domain"]}
        await browser.close()
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"cookies": cookies, "ua": UA}, fh)
    os.chmod(out, 0o600)
    print(json.dumps({"cookie_names": sorted(cookies),
                      "lens": {k: len(v) for k, v in cookies.items()}}))


if __name__ == "__main__":
    asyncio.run(main())
