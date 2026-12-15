"""Real browser user-flow test; explicit CI job with installed Chromium."""
import os,subprocess,sys,time,urllib.request
from playwright.sync_api import sync_playwright

def test_browser_workstation(tmp_path):
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
    url=f"http://127.0.0.1:{port}"
    proc=subprocess.Popen([sys.executable,"-m","nido.workstation","--port",str(port),"--registry",str(tmp_path/"runs.json")],
                          stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(url,timeout=.2).close();break
            except OSError:time.sleep(.1)
        else:raise RuntimeError("workstation did not start")
        with sync_playwright() as p:
            b=p.chromium.launch(headless=True)
            page=b.new_page()
            page.goto(url)
            page.select_option('select[name="problem"]',"custom")
            page.select_option('select[name="algorithm"]',"nsga2-fast")
            page.fill('input[name="population"]',"8")
            page.fill('input[name="generations"]',"2")
            page.get_by_role("button",name="Run optimization").click()
            page.wait_for_function("document.getElementById('status').textContent === 'completed'",timeout=20000)
            assert "24/24" in page.locator("#rows").inner_text()
            assert page.locator("#chart").is_visible()
            with page.expect_download() as download:
                page.get_by_role("button",name="Export selected experiment JSON").click()
            assert download.value.suggested_filename.endswith(".json")
            b.close()
        assert (tmp_path/"runs.json").is_file()
    finally:
        proc.terminate();proc.wait(timeout=10)
