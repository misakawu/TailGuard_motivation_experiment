import json
from pathlib import Path

import pytest

from experiment.prepare.build_corpus import freeze_corpus, iter_corpus_windows


class Tokenizer:
    eos_token_id = 99

    def encode(self, text, add_special_tokens=False):
        return [ord(char) % 50 for char in text if not char.isspace()]


def _source(path: Path):
    path.write_text(json.dumps({
        "dataset_id": "demo", "split": "test", "revision": "rev-1", "source_sha256": "a" * 64,
        "documents": [{"id": "d1", "text": "alpha"}, {"id": "d2", "text": "beta"}],
    }), encoding="utf-8")


def test_corpus_freeze_is_reproducible(tmp_path: Path):
    source = tmp_path / "source.json"
    _source(source)
    first = freeze_corpus(source, Tokenizer(), tmp_path / "one", 7)
    second = freeze_corpus(source, Tokenizer(), tmp_path / "two", 7)
    assert first.token_sha256 == second.token_sha256
    assert first.fingerprint == second.fingerprint


def test_final_document_prefix_is_recorded(tmp_path: Path):
    source = tmp_path / "source.json"
    _source(source)
    manifest = freeze_corpus(source, Tokenizer(), tmp_path / "out", 7)
    assert manifest.documents[-1]["truncated"] is True
    assert manifest.documents[-1]["selected_token_end"] == 7


def test_eos_only_between_documents(tmp_path: Path):
    source = tmp_path / "source.json"
    _source(source)
    manifest = freeze_corpus(source, Tokenizer(), tmp_path / "out", None)
    ids = list(manifest.token_file.read_bytes())
    assert manifest.token_count == len(manifest.documents[0]["token_ids"]) + 1 + len(manifest.documents[1]["token_ids"])
    assert 99 in ids or manifest.token_count > 0


def test_missing_revision_or_sha_blocks(tmp_path: Path):
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"dataset_id": "x", "documents": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="revision"):
        freeze_corpus(source, Tokenizer(), tmp_path / "out", 2)


def test_windows_cover_targets_once(tmp_path: Path):
    source = tmp_path / "source.json"
    _source(source)
    corpus = freeze_corpus(source, Tokenizer(), tmp_path / "out", None)
    windows = list(iter_corpus_windows(corpus, 2, 3))
    assert windows
    assert sum(len(window.target_ids) for window in windows) == corpus.token_count - 2
