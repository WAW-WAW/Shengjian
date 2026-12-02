"""Build the Windows single-file launcher with the source tree from one Git revision."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def build(revision, output):
    output.mkdir(parents=True, exist_ok=True)
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    source = output / "Shengjian-source.zip"
    exe = output / "Shengjian.exe"
    guide = output / "Shengjian-Guide.html"
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        scratch = Path(tmp)
        payload = scratch / source.name
        subprocess.run(["git", "archive", "--format=zip", "-o", str(payload), revision], cwd=ROOT, check=True)
        with zipfile.ZipFile(payload) as archive:
            web = "app/studio/studio_web/"
            html = archive.read(web + "guide.html").replace(b'<link rel="stylesheet" href="guide.css">',
                    b"<style>" + archive.read(web + "guide.css") + b"</style>")
            inputs = []
            for name in ("Gpu.cs", "Shengjian.cs"):
                path = scratch / name
                path.write_bytes(archive.read("tools/windows/" + name))
                inputs.append(str(path))
        binary = scratch / exe.name
        subprocess.run([str(compiler), "/nologo", "/codepage:65001", "/utf8output", "/platform:x64",
                        "/target:exe", "/optimize+", "/r:System.IO.Compression.dll",
                        "/r:System.Windows.Forms.dll", "/out:" + str(binary),
                        "/resource:" + str(payload) + ",Shengjian.source.zip", *inputs], check=True)
        os.replace(payload, source)
        os.replace(binary, exe)
        guide.write_bytes(html)
    items = [hashlib.sha256(p.read_bytes()).hexdigest() + "  " + p.name for p in (exe, source, guide)]
    (output / "SHA256SUMS.txt").write_text("\n".join(items) + "\n", encoding="ascii")
    print("\n".join(items))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    build(args.revision, args.out.resolve())
