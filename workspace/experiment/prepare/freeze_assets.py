"""Inventory existing local assets with file hashes; do not infer download history."""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import importlib.metadata
from pathlib import Path

from ..freeze_track_a import canonical_json, read_json, sha256_file, write_frozen


def inventory_assets(specs):
    assets = []
    for spec in specs:
        path = Path(spec['path'])
        patterns = spec.get('patterns', ['*'])
        paths = sorted(p for p in path.rglob('*') if p.is_file()) if path.is_dir() else [path] if path.is_file() else []
        files = []
        for file in paths:
            relative = file.relative_to(path).as_posix() if path.is_dir() else file.name
            if not any(fnmatch.fnmatch(relative, pattern) for pattern in patterns):
                continue
            files.append({'path': relative, 'size_bytes': file.stat().st_size, 'sha256': sha256_file(file)})
        metadata_path = path / 'asset_manifest.json'
        provenance = read_json(metadata_path) if metadata_path.is_file() else {}
        # Historical claims are only attributed to the on-disk evidence, never silently certified.
        asset = {'asset_id': spec['asset_id'], 'purpose': spec.get('purpose', 'unknown'),
                 'path': str(path.resolve()), 'status': 'present' if files else 'missing',
                 'source': provenance.get('source', 'unknown'),
                 'repo_id': provenance.get('repo_id', 'unknown'),
                 'revision': provenance.get('resolved_revision', 'unknown'),
                 'source_evidence': {'path': str(metadata_path.resolve()), 'sha256': sha256_file(metadata_path),
                                     'claim_status': 'recorded by local manifest; remote history not revalidated'}
                 if provenance else spec.get('source_evidence', 'unknown'),
                 'files': files, 'total_size_bytes': sum(f['size_bytes'] for f in files),
                 'content_sha256': hashlib.sha256(canonical_json(files).encode()).hexdigest()}
        assets.append(asset)
    return {'schema_version': 1, 'assets': assets}


def default_specs(data_root: Path, batch: Path):
    specs = [{'asset_id': 'qwen2.5-7b-instruct', 'purpose': 'measured model weights and config',
              'path': str(data_root / 'models/qwen2.5-7b-instruct'), 'patterns': ['*.safetensors', '*config.json', 'model.safetensors.index.json']},
             {'asset_id': 'qwen-tokenizer', 'purpose': 'tokenizer and embedded chat template',
              'path': str(data_root / 'models/qwen2.5-7b-instruct'), 'patterns': ['tokenizer*', 'vocab*', 'merges.txt', 'special_tokens*', 'added_tokens*']}]
    for name in ['topiocqa', 'qrecc', 'longbench', 'sharedgpt.json', 'slimpajama_validation', 'wikitext103_raw_test']:
        specs.append({'asset_id': name, 'purpose': 'QA/background or formal PPL source', 'path': str(data_root / 'datasets' / name)})
    specs.extend([{'asset_id': 'formal-ppl-inputs', 'purpose': 'actually measured token windows and corpus manifests',
                   'path': str(batch / 'tasks/inputs.json')},
                  {'asset_id': 'formal-qa-manifest', 'purpose': 'actually measured QA prompts, hashes and references',
                   'path': str(batch / 'inputs/qa_manifest.jsonl')}])
    return specs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--batch-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--inventory-doc', type=Path)
    args = parser.parse_args()
    inventory = inventory_assets(default_specs(args.data_root, args.batch_dir))
    config_path = args.data_root / 'models/qwen2.5-7b-instruct/tokenizer_config.json'
    template = read_json(config_path).get('chat_template')
    inventory['chat_template'] = {'path': str(config_path.resolve()), 'field': 'chat_template',
                                  'sha256': hashlib.sha256(template.encode()).hexdigest() if isinstance(template, str) else None}
    environment = read_json(args.batch_dir / 'environment/environment.json')
    inventory['formal_environment'] = {key: environment.get(key, 'unknown') for key in
                                       ['model_sha256', 'tokenizer_sha256', 'packages', 'source_fingerprint', 'image_id']}
    versions = {}
    for name in ['transformers', 'tokenizers']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = 'not installed in inventory process'
    inventory['inventory_process_packages'] = versions
    manifest_path = args.batch_dir / 'inputs/qa_manifest.jsonl'
    from ..freeze_track_a import read_ndjson
    manifest_templates = sorted({r['chat_template_fingerprint'] for r in read_ndjson(manifest_path)})
    inventory['formal_manifest_template_fingerprints'] = manifest_templates
    inventory['template_matches_formal_manifest'] = manifest_templates == [inventory['chat_template']['sha256']]
    # Existing environment hash_path uses file name + per-file digest, not inventory canonical JSON.
    from ..environment import hash_path
    model_path = args.data_root / 'models/qwen2.5-7b-instruct'
    model_digest = hash_path(model_path, patterns=('*.safetensors', 'pytorch_model*.bin'))
    tokenizer_digest = hash_path(model_path, patterns=('tokenizer*', 'vocab*', 'merges.txt', 'special_tokens_map.json', 'added_tokens.json'))
    inventory['formal_fingerprint_comparison'] = {
        'current_model_sha256': model_digest, 'model_matches': model_digest == environment.get('model_sha256'),
        'current_tokenizer_sha256': tokenizer_digest, 'tokenizer_matches': tokenizer_digest == environment.get('tokenizer_sha256')}
    write_frozen(args.output, canonical_json(inventory))
    if args.inventory_doc:
        lines = ['# Local Asset Inventory', '', 'Current local content is frozen by `data/asset_manifest.json`. '
                 'Unknown history/revisions remain unknown; local PPL provenance claims are attributed to existing manifests. '
                 'No assets were downloaded or upgraded.', '', '| Asset | State | Bytes | Revision | Content SHA256 |',
                 '| --- | --- | ---: | --- | --- |']
        for a in inventory['assets']:
            lines.append(f"| {a['asset_id']} | {a['status']} | {a['total_size_bytes']} | {a['revision']} | `{a['content_sha256']}` |")
        lines += ['', 'Formal template/fingerprint checks:', '', '```json', canonical_json({
            'template_matches': inventory['template_matches_formal_manifest'],
            **inventory['formal_fingerprint_comparison']}), '```', '',
            'Formal PPL inputs are the frozen `tasks/inputs.json`, with local SlimPajama and WikiText provenance. '
            'Formal tokenizer software versions come from the original environment evidence; '
            'trace construction records its own exact versions and checks measured prompt token equivalence.']
        args.inventory_doc.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Inventoried {len(inventory["assets"])} assets; bytes={sum(a["total_size_bytes"] for a in inventory["assets"])}')


if __name__ == '__main__':
    main()
