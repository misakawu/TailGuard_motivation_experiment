# Local Asset Inventory

Current local content is frozen by `data/asset_manifest.json`. Unknown history/revisions remain unknown; local PPL provenance claims are attributed to existing manifests. No assets were downloaded or upgraded.

| Asset | State | Bytes | Revision | Content SHA256 |
| --- | --- | ---: | --- | --- |
| qwen2.5-7b-instruct | present | 15231307851 | unknown | `50b166ea83f3545b0b451e12a1b0fc4d67ed96e2239dc9a0dc3a682ae77bad9c` |
| qwen-tokenizer | present | 11487622 | unknown | `1246e41ee3fee52753f76dad01460556d832d7f44718e99c0d730dd68b7fb18a` |
| topiocqa | present | 97495238 | unknown | `dd945e099059165d52c3cd26e4d04cb71b9a349a58cb8e5d1ef347114d066822` |
| qrecc | present | 86150265 | unknown | `e0d4fef8b6a1fd60694ad58413067748b84db09e5a11eb13d3b0a017f4ca1647` |
| longbench | present | 366705323 | unknown | `f155f3a85d610db37c0a1668d4e6aa142a0f82fcc5a01510f6a32accadcbf0d3` |
| sharedgpt.json | present | 426474586 | unknown | `91d9d5eb6d523f66e7dc36282d9f3950bc8c5e680963f5ecfda35c076bd79227` |
| slimpajama_validation | present | 23016161 | b5f90f419b7489cdba26fdbc8c022fcb5562f968 | `60d0e656b0247b7f7bfb682dccd78b4d9ab1bd47d2ec2002b26d443b0ebd6e5d` |
| wikitext103_raw_test | present | 743757 | b08601e04326c79dfdd32d625aee71d232d685c3 | `222d22b2839b4861110e042d208d215f7eef3a3a6889cb2b4f6a1cf65d75f5a9` |
| formal-ppl-inputs | present | 191500527 | unknown | `07ecd88b2dc0c651c4b4338e8a495acc75d1c0a9f29d56155b015162bcf9a213` |
| formal-qa-manifest | present | 3116110 | unknown | `d3c7468003f92ae26bda0cdada15caf15b402131c034ca7340d61d0d355d70e4` |

Formal template/fingerprint checks:

```json
{
  "current_model_sha256": "b974f76829d6d0ee726707cb1cca25ff4655a5a339fae6057fa5f44f47d95679",
  "current_tokenizer_sha256": "fb12708f6d0ed23c125e7d8f655672b1a2d182f4fd7f5ae1fdc0181a0d374097",
  "model_matches": true,
  "template_matches": true,
  "tokenizer_matches": true
}

```

Formal PPL inputs are the frozen `tasks/inputs.json`, with local SlimPajama and WikiText provenance. Formal tokenizer software versions come from the original environment evidence; trace construction records its own exact versions and checks measured prompt token equivalence.
