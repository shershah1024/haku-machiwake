# Licence check: Haku Machiwake (Apache-2.0 weights)

Checked 3-4 Dec 2026 by reading each source's own licence file. Question for each row: can weights built from it be released under Apache-2.0?

| Item | Role | Licence (where read) | OK for Apache-2.0 weights? |
|---|---|---|---|
| google/embeddinggemma-2 @ f9972ac2 | Base (audio subsample + layers 0-3; 2-3 fine-tuned) | Apache-2.0 | Yes (NOTICE) |
| Our own earlier checkpoint (same architecture, trained on smart-turn-data-v3.2) | Warm start | Apache-2.0 (ours) | Yes |
| pipecat-ai/smart-turn-data-v3.2-train, shards 0-80 | Training (264,418 clips) | CC BY 4.0 (dataset LICENSE) | Yes, with attribution |
| smart-turn shards 81-82, human clips | Dev selection only | CC BY 4.0 | Not in weights |
| Gridspace-Stanford Harper Valley | Training (17,605 pauses) + dev (58 calls, 1,229 pauses) | CC BY 4.0 (repo LICENSE: "Attribution 4.0 International"); p99lab's NOTICE says the same | Yes, with attribution |
| ICSI Meeting Corpus (aaronyee/icsi-meeting-corpus, unmodified Edinburgh copy) | Training (83,732 pauses) + dev (5 meetings, 4,544 pauses) | CC BY 4.0 (ICSI/LICENCE.txt: "The ICSI corpus and its annotations are released under ... CC BY 4.0") | Yes, with attribution |
| edinburghcstr/ami, train split (IHM + SDM) | Training (4,892 pauses after balancing) | CC BY 4.0 (corpus licence page) | Yes, with attribution |
| AMI validation / test meetings | Validation: calibration of the warm-start checkpoint; test: sealed evaluation only | CC BY 4.0 | Not in weights |
| Augmentation (noise, RIR, μ-law telephony, noise floor, comfort noise) | Training | Generated in code | Yes |
| livekit/eot-bench-data | Final evaluation only, once | CC BY 4.0 | Not in weights |
| LibriSpeech | Not used (skipped for time) | – | – |
| otoSpeech, Switchboard, Fisher, private or customer audio | **Not used** | – | – |

**Verdict:** Apache-2.0 release allowed. NOTICE credits EG2, smart-turn-data, Harper Valley, ICSI and AMI.
