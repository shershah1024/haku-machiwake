# Evaluation (4 Dec 2026)

Model: EG2 audio tower layers 0–3 (2–3 fine-tuned) + 202k EOT head; the checkpoint was chosen on the dev set only.

## Protocol and honesty checks
- **Selection:** the checkpoint and all `config.json` policies/thresholds were chosen on a dev set (58 held-out HarperValleyBank calls, 5 held-out ICSI meetings, smart-turn v3.2 shards 81–82 human clips). eot-bench was scored only after selection and was not used to choose anything.
- **eot-bench:** `livekit/eot-bench` @ `1769c562`, dataset `livekit/eot-bench-data` @ `ae834af9` (CC BY 4.0), official score point 0.2 s, min silence 100 ms. The model was scored with PyTorch fp32 using the harness's causal slicing and replayed through `eot-harness`. For every language, the span set equals the committed one row for row and the (id, span, timestamp) points equal those of the committed Smart Turn run. Metrics are the harness's own policy sweep. Recomputing from the committed predictions reproduces every published competitor number exactly.
- **Competitors:** committed leaderboard runs, not re-run. With n ≈ 800–1,100 hold spans per language, differences under ~3 points within one language are within noise.

## False cut-offs at 300 ms mean-latency budget, % (lower is better)

| lang | n spans | **Haku Machiwake** | SAVA | Smart Turn v3.2 | turn-1-mini (EN) |
|---|---:|---:|---:|---:|---:|
| ar | 963 | 28.9 | 45.7 | 39.2 | – |
| de | 977 | 22.7 | 31.4 | 35.5 | – |
| en | 3902 | 36.5 | 43.0 | 46.8 | 39.6 |
| es | 1082 | 27.1 | 37.2 | 38.7 | – |
| fr | 958 | 20.8 | 31.7 | 38.9 | – |
| hi | 952 | 30.4 | 36.8 | 42.6 | – |
| id | 1145 | 37.1 | 41.7 | 46.2 | – |
| it | 833 | 29.3 | 36.3 | 44.1 | – |
| ja | 1050 | 29.1 | 39.0 | 34.9 | – |
| ko | 759 | 22.0 | 22.8 | 30.1 | – |
| nl | 847 | 26.0 | 28.4 | 42.3 | – |
| pt | 1047 | 32.1 | 37.1 | 42.7 | – |
| tr | 763 | 27.8 | 39.4 | 43.3 | – |
| zh | 952 | 27.0 | 49.7 | 42.9 | – |
| **mean of 14** | 16230 | 28.3 | 37.2 | 40.6 | – |

## False cut-offs at 600 ms mean-latency budget, %

| lang | n spans | **Haku Machiwake** | SAVA | Smart Turn v3.2 | turn-1-mini (EN) |
|---|---:|---:|---:|---:|---:|
| ar | 963 | 11.2 | 14.4 | 13.2 | – |
| de | 977 | 9.0 | 11.6 | 14.2 | – |
| en | 3902 | 19.5 | 20.7 | 22.9 | 18.7 |
| es | 1082 | 12.8 | 16.0 | 17.3 | – |
| fr | 958 | 8.2 | 9.1 | 10.6 | – |
| hi | 952 | 5.4 | 5.6 | 6.5 | – |
| id | 1145 | 13.6 | 15.4 | 15.9 | – |
| it | 833 | 10.4 | 14.1 | 15.2 | – |
| ja | 1050 | 9.5 | 8.5 | 11.2 | – |
| ko | 759 | 7.1 | 8.4 | 9.7 | – |
| nl | 847 | 10.1 | 11.9 | 13.4 | – |
| pt | 1047 | 10.0 | 12.7 | 13.1 | – |
| tr | 763 | 11.6 | 18.2 | 17.9 | – |
| zh | 952 | 11.0 | 16.0 | 13.2 | – |
| **mean of 14** | 16230 | 10.7 | 13.0 | 13.9 | – |

## Mean latency at 5% false cut-offs, ms

| lang | n spans | **Haku Machiwake** | SAVA | Smart Turn v3.2 | turn-1-mini (EN) |
|---|---:|---:|---:|---:|---:|
| ar | 963 | 824 | 839 | 814 | – |
| de | 977 | 917 | 930 | 963 | – |
| en | 3902 | 1268 | 1299 | 1384 | 1169 |
| es | 1082 | 895 | 944 | 980 | – |
| fr | 958 | 787 | 814 | 873 | – |
| hi | 952 | 609 | 605 | 639 | – |
| id | 1145 | 915 | 934 | 945 | – |
| it | 833 | 967 | 1010 | 980 | – |
| ja | 1050 | 786 | 807 | 837 | – |
| ko | 759 | 722 | 710 | 734 | – |
| nl | 847 | 884 | 860 | 884 | – |
| pt | 1047 | 828 | 860 | 836 | – |
| tr | 763 | 943 | 983 | 1013 | – |
| zh | 952 | 891 | 1001 | 959 | – |
| **mean of 14** | 16230 | 874 | 900 | 917 | – |

## Mean latency at 10% false cut-offs, ms

| lang | n spans | **Haku Machiwake** | SAVA | Smart Turn v3.2 | turn-1-mini (EN) |
|---|---:|---:|---:|---:|---:|
| ar | 963 | 630 | 678 | 636 | – |
| de | 977 | 552 | 662 | 706 | – |
| en | 3902 | 890 | 885 | 956 | 862 |
| es | 1082 | 685 | 725 | 769 | – |
| fr | 958 | 522 | 568 | 608 | – |
| hi | 952 | 480 | 502 | 532 | – |
| id | 1145 | 710 | 745 | 748 | – |
| it | 833 | 604 | 754 | 746 | – |
| ja | 1050 | 577 | 542 | 622 | – |
| ko | 759 | 436 | 572 | 586 | – |
| nl | 847 | 602 | 657 | 700 | – |
| pt | 1047 | 613 | 659 | 668 | – |
| tr | 763 | 651 | 811 | 779 | – |
| zh | 952 | 642 | 733 | 679 | – |
| **mean of 14** | 16230 | 614 | 678 | 695 | – |

## English cohorts, false cut-offs at 300 ms, %

| lang | n spans | **Haku Machiwake** | SAVA | Smart Turn v3.2 | turn-1-mini (EN) |
|---|---:|---:|---:|---:|---:|
| en_general | 400 turns, 850 holds | 23.5 | 37.0 | 35.2 | 22.6 |
| en_accented | 800 turns | 35.9 | 39.5 | 51.3 | 38.2 |
| en_short_turns | 1,088 turns | 49.3 | 55.3 | 54.8 | 60.7 |
| en | 3902 | 36.5 | 43.0 | 46.8 | 39.6 |

## AUC at the 0.2 s score point (x100)

| lang | n spans | **Haku Machiwake** | SAVA | Smart Turn v3.2 | turn-1-mini (EN) |
|---|---:|---:|---:|---:|---:|
| ar | 963 | 83.8 | 76.6 | 76.0 | – |
| de | 977 | 87.8 | 86.7 | 81.0 | – |
| en | 3902 | 86.2 | 87.4 | 81.8 | 93.8 |
| es | 1082 | 87.4 | 83.6 | 77.6 | – |
| fr | 958 | 88.2 | 86.0 | 81.4 | – |
| hi | 952 | 83.1 | 81.9 | 71.9 | – |
| id | 1145 | 80.7 | 79.8 | 76.3 | – |
| it | 833 | 85.6 | 79.7 | 76.3 | – |
| ja | 1050 | 86.3 | 85.1 | 81.2 | – |
| ko | 759 | 88.8 | 86.9 | 84.2 | – |
| nl | 847 | 85.5 | 86.3 | 78.6 | – |
| pt | 1047 | 83.4 | 80.9 | 78.3 | – |
| tr | 763 | 84.8 | 78.2 | 73.8 | – |
| zh | 952 | 84.2 | 74.0 | 74.5 | – |
| en_general | 400 turns, 850 holds | 90.8 | 85.2 | 84.5 | 97.0 |
| en_accented | 800 turns | 86.9 | 89.7 | 80.7 | 95.3 |
| en_short_turns | 1,088 turns | 82.0 | 86.5 | 79.9 | 85.9 |
| **mean of 14** | 16230 | 85.4 | 82.4 | 78.1 | – |

Haku Machiwake is lower than SAVA in 14/14 and than Smart Turn v3.2 in 14/14 languages (300 ms).

## Dev set (held out; used for selection)
Cut-offs at 300 / 600 ms mean-latency budget (%), AUC. Dialogue = HVB + ICSI (4,111 holds, 1,662 ends).

| | dialogue | HarperValley calls | ICSI meetings | smart-turn human AUC |
|---|---|---|---|---:|
| **Haku Machiwake** | **42.8 / 22.5 / .843** | 64.1 / 42.7 / .784 | 40.9 / 19.0 / .853 | .983 |

## AMI meetings (sealed test, clip protocol, 200 ms pause), AUC
| | AMI ihm (n=126) | AMI sdm (n=122) |
|---|---:|---:|
| Haku Machiwake | .628 | .540 |
| Smart Turn v3.2 | **.646** | **.610** |

## Sensitivity to a −90 dBFS noise floor (40 parity clips × 3 seeds)
| | mean \|Δp\| | p90 | max |
|---|---:|---:|---:|
| Haku Machiwake | .026 | .065 | .195 |

## Export parity (40 clips vs `parity_ref_pytorch.json`)
| | max \|Δp\| | mean \|Δp\| | decisions agree at 0.3574 |
|---|---:|---:|---|
| ONNX fp32 (onnxruntime CPU) | 9e-7 | 2e-7 | 40/40 |
| Core ML int8, CPU + Neural Engine (M-series Mac) | .0104 | .0027 | 40/40 |
| Core ML int8, CPU only | .0078 | .0026 | 40/40 |
| Core ML int8, ALL | .0082 | .0020 | 40/40 |
Rule: max |Δp| ≤ 0.03 and identical decisions on every clip more than 0.01 from the cut. Details: `coreml/parity_coreml_mbp.json`, `onnx/parity_onnx.json`.

## Not evaluated
- No real-call backtest on private traffic: tune the policy on your own traffic.
- On-device latency (Apple M1, macOS, Core ML int8, CPU and Neural Engine, 8 s window): inference median 15.8 ms, p90 16.6 ms (300 runs after 30 warm-up); numpy preprocessing median 2.3 ms, p90 7.1 ms; end to end median 17.4 ms, p90 19.2 ms.
