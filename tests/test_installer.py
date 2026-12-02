"""Exercise interrupted downloads, digest validation and model reuse without a GPU."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase, mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import asset_download as download
import prepare_models as models


class AssetChecks(TestCase):
    def test_resume_and_digest(self):
        contents = bytes(range(128))
        requests = []

        class Server(BaseHTTPRequestHandler):
            def do_GET(self):
                first, last = map(int, self.headers["Range"][6:].split("-"))
                requests.append((first, last))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {first}-{last}/{len(contents)}")
                self.end_headers()
                self.wfile.write(contents[first:last + 1])

            def log_message(self, *args):
                pass

        with TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Server) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                path = Path(tmp) / "model.bin"
                digest = hashlib.sha256(contents).hexdigest()
                spec = {"size": len(contents), "sha256": digest,
                        "url": f"http://127.0.0.1:{server.server_port}/model"}
                partial = path.with_name(path.name + "." + digest[:12] + ".partial")
                partial.write_bytes(contents[:32] + bytes(96))
                record = partial.with_suffix(".chunks.json")
                download.write_json(record, {"hash": digest, "chunk": 32, "done": [0]})
                with mock.patch.object(download, "CHUNK", 32):
                    download.fetch(path, spec)
                    download.fetch(path, spec)
                self.assertEqual(sorted(requests), [(32, 63), (64, 95), (96, 127)])
                self.assertEqual(path.read_bytes(), contents)
                self.assertFalse(record.exists())
                bad = Path(tmp) / "bad"
                bad.write_bytes(bytes(len(contents)))
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    download.fetch(path.with_name("other"), spec, bad)
                self.assertFalse(path.with_name("other").exists())
            finally:
                server.shutdown()
                thread.join()

    def test_cache_hit_skips_remote_and_missing_file_is_repaired(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            src = home / "upstream"
            expected = {}
            for name in ("llm.pt", "flow.pt"):
                blob = (name + "-fixture").encode()
                (src / "cosy").mkdir(parents=True, exist_ok=True)
                (src / "cosy" / name).write_bytes(blob)
                expected["cosy/" + name] = {"sha256": hashlib.sha256(blob).hexdigest(), "size": len(blob)}
            rules = home / "model-sources.json"
            rules.write_text(json.dumps({"common": {}, "gpu": expected}))

            def convert(folder, sources, old, new):
                (folder / new).write_bytes((folder / old).read_bytes())

            dest = home / "installed"
            with mock.patch.object(models, "__file__", str(home / "prepare_models.py")), \
                    mock.patch.object(models, "convert_one", side_effect=convert) as pack:
                models.prepare(dest, src)
                self.assertEqual(pack.call_count, 2)
                with mock.patch.object(models, "fetch", side_effect=AssertionError("unexpected download")):
                    models.prepare(dest)
                (dest / "cosy/ar.safetensors").unlink()
                models.prepare(dest, src, verify=True)
                self.assertEqual(pack.call_count, 3)
