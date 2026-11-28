"""Read-only Track A evidence inventory. Never repair or rewrite source evidence."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def safe_path(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or not (root / path).resolve().is_relative_to(root.resolve()):
        raise ValueError(f'path escape: {relative}')
    return root / path


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n'


def write_frozen(path: Path, content: str) -> None:
    """Idempotent publication: never overwrite an existing different freeze."""
    data = content.encode('utf-8')
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open('xb') as handle:
            handle.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError(f'frozen content differs: {path}')


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_ndjson(path: Path):
    with path.open(encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except (ValueError, TypeError) as exc:
                    yield {'_parse_error': str(exc), '_line': line_number}


def check_archive(batch: Path) -> dict:
    manifests = sorted(batch.glob('archive_manifest*.json'))
    result = {'valid': True, 'missing': [], 'tampered': [], 'manifests': []}
    if not manifests:
        return {**result, 'valid': False, 'missing': ['archive_manifest*.json']}
    for manifest in manifests:
        result['manifests'].append(manifest.name)
        for name, digest in read_json(manifest).get('files', {}).items():
            target = safe_path(batch, name)
            if not target.is_file():
                result['missing'].append(name)
            elif sha256_file(target) != digest:
                result['tampered'].append(name)
    result['valid'] = not result['missing'] and not result['tampered']
    return result


def freeze_batch(batch_dir: Path, verification_dir: Path, output_dir: Path) -> dict:
    roots = {'batch': batch_dir.resolve(), 'verification': verification_dir.resolve()}
    output_dir = output_dir.resolve()
    if any(output_dir.is_relative_to(root) or root.is_relative_to(output_dir) for root in roots.values()):
        raise ValueError('source/output overlap')
    files, missing = [], []
    for source, root in roots.items():
        if not root.is_dir():
            missing.append({'source': source, 'path': '.', 'reason': 'directory missing'})
            continue
        for path in sorted(root.rglob('*')):
            relative = path.relative_to(root).as_posix()
            safe_path(root, relative)
            if path.is_file():
                files.append({'source': source, 'path': relative, 'size_bytes': path.stat().st_size,
                              'sha256': sha256_file(path)})
    required = ['batch.json', 'inputs/qa_manifest.jsonl', 'environment/environment.json',
                'environment/source_snapshot.json', 'raw/generation.ndjson', 'raw/performance.ndjson',
                'raw/corpus_ppl.ndjson', 'raw/ppl_repeat.ndjson']
    for name in required:
        if not (roots['batch'] / name).is_file():
            missing.append({'source': 'batch', 'path': name, 'reason': 'required evidence missing'})
    coverage = defaultdict(lambda: {'count': 0, 'failed': 0})
    parse_errors = []
    for directory in ['raw', 'calibration']:
        for path in sorted((roots['batch'] / directory).glob('*')):
            if path.suffix not in {'.ndjson', '.jsonl'}:
                continue
            for row in read_ndjson(path):
                if '_parse_error' in row:
                    parse_errors.append({'path': str(path.relative_to(roots['batch'])), **row})
                    continue
                key = (directory + '/' + path.stem, str(row.get('dataset', 'unknown')),
                       str(row.get('input_id', row.get('sample_id', 'unknown'))),
                       str(row.get('checkpoint_id', row.get('turn_id', 'unknown'))),
                       str(row.get('profile', 'unknown')), str(row.get('repeat', 'unknown')))
                coverage[key]['count'] += 1
                coverage[key]['failed'] += int(row.get('ok') is False or row.get('status') in
                                              {'failed', 'failure', 'oom', 'refused', 'incomplete'})
    env_path = roots['batch'] / 'environment/environment.json'
    env = read_json(env_path) if env_path.exists() else {}
    metadata = {}
    for key in ['git_revision', 'source_fingerprint', 'image_digest', 'image_id', 'image_repo_digests',
                'argv', 'device', 'jetpack', 'packages', 'model_sha256', 'tokenizer_sha256']:
        metadata[key] = {'value': env[key]} if env.get(key) is not None else {
            'value': None, 'reason': 'not recoverable from frozen environment/environment.json'}
    verification_path = roots['verification'] / 'independent_verification.json'
    index = {'schema_version': 1, 'batch_id': batch_dir.name, 'roots': {k: str(v) for k, v in roots.items()},
             'files': files, 'missing': missing, 'parse_errors': parse_errors,
             'archive': check_archive(roots['batch']), 'metadata': metadata,
             'independent_verification': read_json(verification_path) if verification_path.exists()
             else {'valid': None, 'reason': 'independent verification missing'},
             'coverage': [dict(zip(['phase', 'dataset', 'input_id', 'checkpoint', 'profile', 'repeat'], key), **counts)
                          for key, counts in sorted(coverage.items())]}
    write_frozen(output_dir / 'track_a_evidence_index.json', canonical_json(index))
    hashes = {'roots': index['roots'], 'files': files}
    write_frozen(output_dir / 'track_a_sha256.json', canonical_json(hashes))
    return index


def verify_frozen(output_dir: Path) -> dict:
    frozen = read_json(output_dir / 'track_a_sha256.json')
    index = read_json(output_dir / 'track_a_evidence_index.json')
    missing, tampered = [], []
    if frozen['files'] != index['files'] or frozen['roots'] != index['roots']:
        tampered.append('track_a_evidence_index.json')
    for entry in frozen['files']:
        path = safe_path(Path(frozen['roots'][entry['source']]), entry['path'])
        identity = entry['source'] + '/' + entry['path']
        if not path.is_file():
            missing.append(identity)
        elif path.stat().st_size != entry['size_bytes'] or sha256_file(path) != entry['sha256']:
            tampered.append(identity)
    return {'valid': not missing and not tampered, 'missing': missing, 'tampered': tampered}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-dir', type=Path)
    parser.add_argument('--verification-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.verify:
        result = verify_frozen(args.output_dir)
        print(canonical_json(result), end='')
        return 0 if result['valid'] else 1
    if not args.batch_dir or not args.verification_dir:
        parser.error('--batch-dir and --verification-dir required when freezing')
    index = freeze_batch(args.batch_dir, args.verification_dir, args.output_dir)
    print(canonical_json({'files': len(index['files']), 'archive': index['archive'], 'missing': index['missing']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
