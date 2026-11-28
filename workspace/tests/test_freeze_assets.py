import json
from experiment.prepare.freeze_assets import inventory_assets


def test_recursive_hash_missing_unknown_and_deterministic_output(tmp_path):
    root = tmp_path / 'model'
    root.mkdir()
    (root / 'nested').mkdir()
    file = root / 'nested/file'
    file.write_bytes(b'abc')
    specs = [{'asset_id': 'model', 'path': str(root), 'purpose': 'test'},
             {'asset_id': 'absent', 'path': str(tmp_path / 'missing'), 'purpose': 'missing'}]
    a = inventory_assets(specs)
    assert a == inventory_assets(specs)
    assert a['assets'][0]['files'][0]['sha256'] == 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
    assert a['assets'][0]['total_size_bytes'] == 3
    assert a['assets'][0]['revision'] == 'unknown'
    assert a['assets'][1]['status'] == 'missing'
    file.write_bytes(b'abcd')
    assert a['assets'][0]['content_sha256'] != inventory_assets(specs)['assets'][0]['content_sha256']


def test_verified_revision_requires_explicit_evidence(tmp_path):
    root = tmp_path / 'asset'
    root.write_text('x')
    item = inventory_assets([{'asset_id': 'a', 'path': str(root), 'source_evidence': 'unknown'}])['assets'][0]
    assert item['source'] == 'unknown'
    assert item['revision'] == 'unknown'
