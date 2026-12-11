## Tests for the data retrieval code. A small local web server stands in for CMS, so nothing touches the internet.
import functools
import http.server
import threading
import zipfile
from pathlib import Path
import pytest
from health_claim_denials import fetch_data as F


## Quiet file server for one folder; the fixture below starts it on a free local port.
class Quiet(http.server.SimpleHTTPRequestHandler):
    ## Do not print a log line per request.
    def log_message(self, *args):
        pass


## Write a zip at <root>/<year>/transparency-in-coverage-puf.zip with the given member names and contents.
def make_zip(root: Path, year: int, members: dict) -> Path:
    path = root / str(year) / "transparency-in-coverage-puf.zip"
    path.parent.mkdir(parents=True)
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return path


## A local server rooted at a temp folder; yields (root folder, base URL).
@pytest.fixture
def server(tmp_path):
    root = tmp_path / "www"
    root.mkdir()
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(root)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield root, f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


## A good release is downloaded, unpacked, fingerprinted, and a second call keeps the copy instead of downloading again.
def test_download_extract_and_cache(server, tmp_path):
    root, base = server
    zp = make_zip(root, 2099, {"Book.xlsx": b"not really excel"})
    raw = tmp_path / "raw"
    first = F.fetch_release(2099, raw, base)
    assert first["status"] == "downloaded" and first["workbook"] == "Book.xlsx"
    assert (raw / "2099" / "Book.xlsx").read_bytes() == b"not really excel"
    assert first["sha256"] == F.sha256_file(zp) and first["bytes"] == zp.stat().st_size
    assert F.fetch_release(2099, raw, base)["status"] == "cached"


## fetch_all writes a manifest that records the source and each file's fingerprint.
def test_manifest_written(server, tmp_path):
    root, base = server
    make_zip(root, 2098, {"Book.xlsx": b"x"})
    raw = tmp_path / "raw"
    rows = F.fetch_all([2098], raw, base)
    import json
    m = json.loads((raw / "manifest.json").read_text())
    assert m["source"] == base and m["releases"][0]["sha256"] == rows[0]["sha256"] and m["retrieved_at"]


## A zip with no workbook, two workbooks, or a damaged body is rejected rather than half used.
def test_bad_zips_rejected(tmp_path):
    for name, members in {"none": {"notes.txt": b"hi"}, "two": {"a.xlsx": b"1", "b.xlsx": b"2"}}.items():
        zp = tmp_path / f"{name}.zip"
        with zipfile.ZipFile(zp, "w") as z:
            for n, d in members.items():
                z.writestr(n, d)
        with pytest.raises(ValueError):
            F.extract_workbook(zp, tmp_path)
    junk = tmp_path / "junk.zip"
    junk.write_bytes(b"this is not a zip file")
    with pytest.raises(zipfile.BadZipFile):
        F.extract_workbook(junk, tmp_path)


## A zip member whose path tries to climb out of the target folder is written inside it, by bare name only.
def test_no_path_traversal(tmp_path):
    zp = tmp_path / "evil.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("../../evil.xlsx", b"x")
    out = tmp_path / "safe" / "out"
    out.mkdir(parents=True)
    assert F.extract_workbook(zp, out) == "evil.xlsx"
    assert (out / "evil.xlsx").exists() and not (tmp_path / "evil.xlsx").exists()


## An unreachable server raises after the retries and leaves no partial file behind.
def test_failed_download_leaves_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(F.time, "sleep", lambda s: None)
    dest = tmp_path / "x" / "puf.zip"
    with pytest.raises(OSError):
        F.download("http://127.0.0.1:9/none.zip", dest, tries=2, timeout=2)
    assert not dest.exists() and not dest.with_name("puf.zip.part").exists()
