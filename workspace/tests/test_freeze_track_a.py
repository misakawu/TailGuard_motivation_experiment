import hashlib
import json
from pathlib import Path

import pytest
from experiment.freeze_track_a import freeze_batch, verify_frozen, safe_path


def test_freeze_hash_missing_archive_and_external_verification(tmp_path):
    batch = tmp_path / 'batch'
    batch.mkdir()
    (batch / 'raw').mkdir()
    raw = batch / 'raw/generation.ndjson'
    raw.write_text(json.dumps({'dataset': 'd', 'input_id': 'a', 'profile': 'full_transformers', 'repeat': 0, 'ok': False}) + '\n')
    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    (batch / 'archive_manifest.v2.json').write_text(json.dumps({'files': {'raw/generation.ndjson': digest, 'gone': 'x'}}))
    verification = tmp_path / 'verification'
    verification.mkdir()
    (verification / 'independent_verification.json').write_text('{"valid": true, "issues": []}')
    output = tmp_path / 'out'
    index = freeze_batch(batch, verification, output)
    assert index['archive']['missing'] == ['gone']
    assert index['independent_verification']['valid'] is True
    assert index['coverage'][0]['failed'] == 1
    assert verify_frozen(output)['valid']
    raw.write_text('changed')
    assert not verify_frozen(output)['valid']
    raw.unlink()
    assert 'batch/raw/generation.ndjson' in verify_frozen(output)['missing']


def test_reject_path_escape_and_symlink(tmp_path):
    root = tmp_path / 'root'
    root.mkdir()
    (root / 'escape').symlink_to(tmp_path)
    for path in ['../secret', '/etc/passwd', 'escape/secret']:
        with pytest.raises(ValueError, match='escape'):
            safe_path(root, path)


def test_no_source_output_overlap(tmp_path):
    with pytest.raises(ValueError, match='overlap'):
        freeze_batch(tmp_path, tmp_path / 'v', tmp_path / 'output')
