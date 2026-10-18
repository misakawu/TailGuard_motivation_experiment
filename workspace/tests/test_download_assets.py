import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiment.prepare.download_assets import _resolve_url, download_asset, download_file


PAYLOAD = b"resumable asset payload"


class _Response:
    def __init__(self, payload, status):
        self.payload = payload
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self, _size=-1):
        payload, self.payload = self.payload, b""
        return payload

    def getcode(self):
        return self.status


class DownloadTests(unittest.TestCase):
    url = "https://assets.invalid/asset"

    def test_resolve_urls_include_dataset_namespace_only_for_datasets(self):
        self.assertEqual(
            _resolve_url("dataset", "org/data", "rev", "a b.json"),
            "https://hf-mirror.com/datasets/org/data/resolve/rev/a%20b.json",
        )
        self.assertEqual(
            _resolve_url("model", "org/model", "rev", "weights.bin"),
            "https://hf-mirror.com/org/model/resolve/rev/weights.bin",
        )

    def test_dataset_asset_uses_resolved_revision_and_upstream_sha(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "sources.json"
            sources.write_text(json.dumps({"assets": {"tiny": {
                "repo_id": "owner/data", "repo_type": "dataset", "revision": "main",
                "include": ["*.json"],
            }}}), encoding="utf-8")
            upstream_sha = hashlib.sha256(b"asset").hexdigest()
            metadata = json.dumps({"sha": "frozen-revision", "siblings": [{
                "rfilename": "data.json", "lfs": {"oid": upstream_sha}, "size": 5,
            }]}).encode("utf-8")
            requests = []
            with patch("experiment.prepare.download_assets.urlopen", side_effect=lambda url, timeout: (
                requests.append(url) or _Response(metadata, 200)
            )):
                def fake_download(url, destination, **kwargs):
                    requests.append(url)
                    self.assertEqual(kwargs["expected_sha256"], upstream_sha)
                    self.assertEqual(kwargs["expected_size"], 5)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(b"asset")
                    return upstream_sha

                with patch("experiment.prepare.download_assets.download_file", side_effect=fake_download):
                    download_asset("tiny", root / "data", sources)
            self.assertIn("/api/datasets/owner/data/revision/main?blobs=true", requests[0])
            self.assertIn("/datasets/owner/data/resolve/frozen-revision/data.json", requests[1])

    def test_metadata_request_retries_with_user_agent_after_forbidden(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "sources.json"
            sources.write_text(json.dumps({"assets": {"tiny": {
                "repo_id": "owner/data", "repo_type": "dataset", "revision": "main",
                "include": ["*.json"],
            }}}), encoding="utf-8")
            calls = []
            metadata = json.dumps({"sha": "frozen", "siblings": [{
                "rfilename": "data.json", "lfs": {"oid": hashlib.sha256(b"asset").hexdigest()}, "size": 5,
            }]}).encode()

            def open_request(request, timeout):
                calls.append(request)
                if len(calls) == 1:
                    from urllib.error import HTTPError
                    raise HTTPError(str(request), 403, "forbidden", {}, None)
                return _Response(metadata, 200)

            with patch("experiment.prepare.download_assets.urlopen", side_effect=open_request):
                with patch("experiment.prepare.download_assets.download_file", side_effect=lambda url, destination, **kwargs: (
                    destination.parent.mkdir(parents=True, exist_ok=True), destination.write_bytes(b"asset"), kwargs["expected_sha256"]
                )[-1]):
                    download_asset("tiny", root / "data", sources)
            self.assertEqual(calls[0], calls[1].full_url)
            self.assertEqual(calls[1].get_header("User-agent"), "TailGuardKV-motivation-experiment/1.0")

    def _open_response(self, requested_ranges):
        def open_request(request, timeout):
            self.assertEqual(timeout, 60)
            range_header = request.get_header("Range")
            requested_ranges.append(range_header)
            offset = int(range_header[6:-1]) if range_header else 0
            return _Response(PAYLOAD[offset:], 206 if offset else 200)

        return open_request

    def test_download_resumes_partial_file(self):
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "asset.bin"
            digest = hashlib.sha256(PAYLOAD).hexdigest()
            partial = destination.with_name(destination.name + ".part")
            partial.write_bytes(PAYLOAD[:8])
            partial.with_name(partial.name + ".meta.json").write_text(
                json.dumps({"url": self.url, "expected_sha256": digest, "expected_size": len(PAYLOAD)}),
                encoding="utf-8",
            )
            ranges = []
            with patch("experiment.prepare.download_assets.urlopen", self._open_response(ranges)):
                download_file(self.url, destination, expected_sha256=digest, expected_size=len(PAYLOAD))
            self.assertEqual(destination.read_bytes(), PAYLOAD)
            self.assertFalse(destination.with_suffix(".bin.part").exists())
            self.assertEqual(ranges, ["bytes=8-"])

    def test_download_discards_partial_from_different_revision(self):
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "asset.bin"
            partial = destination.with_name(destination.name + ".part")
            partial.write_bytes(PAYLOAD[:8])
            partial.with_name(partial.name + ".meta.json").write_text(
                json.dumps({"url": "https://assets.invalid/old-revision", "expected_sha256": None, "expected_size": None}),
                encoding="utf-8",
            )
            ranges = []
            digest = hashlib.sha256(PAYLOAD).hexdigest()
            with patch("experiment.prepare.download_assets.urlopen", self._open_response(ranges)):
                download_file(self.url, destination, expected_sha256=digest, expected_size=len(PAYLOAD))
            self.assertEqual(ranges, [None])
            self.assertEqual(destination.read_bytes(), PAYLOAD)

    def test_download_fails_on_sha256_mismatch(self):
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "asset.bin"
            with patch("experiment.prepare.download_assets.urlopen", self._open_response([])):
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    download_file(self.url, destination, expected_sha256="0" * 64)

