"""Regressions for starting a fresh source checkout without any recordings or weights."""
from contextlib import closing
from http.client import HTTPConnection
from html.parser import HTMLParser
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from launcher import MissingModel
from studio.voice_studio import Studio, make_server


class Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "script" and "src" in a:
            self.paths.append(a["src"])
        if tag == "link" and a.get("rel") == "stylesheet":
            self.paths.append(a["href"])


class CleanCheckout(unittest.TestCase):
    def test_empty_library_assets_and_text_preview(self):
        with TemporaryDirectory() as tmp, make_server(("127.0.0.1", 0), None) as server:
            app = Studio(Path(tmp), MissingModel("请先准备模型。"), None)
            server.studio = app
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                def request(path, payload=None):
                    with closing(HTTPConnection("127.0.0.1", server.server_port, timeout=5)) as conn:
                        data = json.dumps(payload).encode() if payload is not None else None
                        conn.request("POST" if data else "GET", path, body=data,
                                     headers={"Content-Type": "application/json"} if data else {})
                        response = conn.getresponse()
                        self.assertEqual(response.status, 200, path)
                        return response.read()
                state = json.loads(request("/api/state"))
                self.assertEqual((state["voices"], state["jobs"], state["engine"]), ([], [], "unconfigured"))
                page = Assets()
                html = request("/").decode()
                page.feed(html)
                self.assertIn('href="/guide.html"', html)
                self.assertIn("第一次打开", request("/guide.html").decode())
                self.assertTrue(request("/guide.css"))
                self.assertTrue(page.paths)
                for path in page.paths:
                    self.assertTrue(path.startswith("/") and not path.startswith("//"))
                    self.assertTrue(request(path))
                segments = json.loads(request("/api/text/preview", {"text": "现在是18:30。我们出发吧。"}))["segments"]
                self.assertEqual(len(segments), 2)
                self.assertNotIn("18:30", segments[0]["reading"])
            finally:
                server.shutdown()
                thread.join()
                app.close()


if __name__ == "__main__":
    unittest.main()
