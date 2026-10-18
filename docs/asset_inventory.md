# Asset Inventory

All listed dataset, model, tokenizer, manifest, and result files belong under ignored `data/` or `results/` paths. The downloader writes a per-asset `asset_manifest.json` containing source, resolved revision, download time, file sizes, and SHA256 values.

| Asset | Source | Local state |
| --- | --- | --- |
| SharedGPT | Existing `data/sharedgpt.json` | Present; 426,474,586 bytes; SHA256 `7a61fda234ff634d35c5bb42b8ff761f0c1b54a895fec02ef411a9a212f31797` |
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` via `hf-mirror.com` | Configured; download pending |
| TopiOCQA | `Salesforce/TopiOCQA` via `hf-mirror.com` | Configured; download pending |
| QReCC | `Salesforce/QReCC` via `hf-mirror.com` | Configured; download pending |
| LongBench | `THUDM/LongBench` via `hf-mirror.com` | Configured; download pending |
| Frozen quality manifest | Curated candidates and local Qwen tokenizer | Not generated |
| SharedGPT background token trace | Existing SharedGPT and local Qwen tokenizer | Not generated |

The Hugging Face API revision is resolved at download time and saved as an immutable revision in each local asset manifest. The source definition uses `main` only to locate the current revision; experiment results must reference the resolved commit recorded beside the downloaded files.
