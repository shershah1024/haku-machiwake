# Evaluation, v2 (4 Dec 2026)

Model: v2 = EG2 audio tower layers 0–3 (2–3 fine-tuned) + 202k EOT head, checkpoint from step 3920 (end of epoch 1), chosen on the dev set only. Same code and inputs as v1.

## Protocol and honesty checks
- **Selection:** the checkpoint and all `config.json` policies/thresholds were chosen on a dev set (58 held-out HarperValleyBank calls, 5 held-out ICSI meetings, smart-turn v3.2 shards 81–82 human clips). eot-bench was scored once afterwards, for both the epoch-1 and epoch-2 checkpoints; both are shown. The dev pick also scores best on eot-bench.
- **eot-bench:** `livekit/eot-bench` @ `1769c562`, dataset `livekit/eot-bench-data` @ `ae834af9` (CC BY 4.0), official score point 0.2 s, min silence 100 ms. v2 was scored with PyTorch fp32 using the harness's causal slicing and replayed through `eot-harness`. For every language and both checkpoints (28 runs), the span set equals the committed one row for row and the (id, span, timestamp) points equal those of the committed Smart Turn run. Metrics are the harness's own policy sweep. Recomputing from the committed predictions reproduces every published v1 and competitor number exactly.
- **Competitors:** committed leaderboard runs, not re-run. With n ≈ 800–1,100 hold spans per language, differences under ~3 points within one language are within noise.

## False cut-offs at 300 ms mean-latency budget, % (lower is better)

| lang | n spans | **v2** (ep1, dev pick) | v2 ep2 | v1 | SAVA | Smart Turn v3.2 | turn-1-mini (EN) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ar | 963 | 28.9 | 32.0 | 40.4 | 45.7 | 39.2 | – |
| de | 977 | 22.7 | 22.5 | 34.5 | 31.4 | 35.5 | – |
| en | 3902 | 36.5 | 36.4 | 40.3 | 43.0 | 46.8 | 39.6 |
| es | 1082 | 27.1 | 29.2 | 31.8 | 37.2 | 38.7 | – |
| fr | 958 | 20.8 | 23.1 | 27.6 | 31.7 | 38.9 | – |
| hi | 952 | 30.4 | 31.7 | 42.2 | 36.8 | 42.6 | – |
| id | 1145 | 37.1 | 39.4 | 37.7 | 41.7 | 46.2 | – |
| it | 833 | 29.3 | 30.5 | 38.1 | 36.3 | 44.1 | – |
| ja | 1050 | 29.1 | 29.7 | 31.8 | 39.0 | 34.9 | – |
| ko | 759 | 22.0 | 24.3 | 30.9 | 22.8 | 30.1 | – |
| nl | 847 | 26.0 | 27.1 | 38.5 | 28.4 | 42.3 | – |
| pt | 1047 | 32.1 | 32.1 | 36.9 | 37.1 | 42.7 | – |
| tr | 763 | 27.8 | 28.7 | 42.4 | 39.4 | 43.3 | – |
| zh | 952 | 27.0 | 29.8 | 38.5 | 49.7 | 42.9 | – |
| **mean of 14** | 16230 | 28.3 | 29.7 | 36.5 | 37.2 | 40.6 | – |

## False cut-offs at 600 ms mean-latency budget, %

| lang | n spans | **v2** (ep1, dev pick) | v2 ep2 | v1 | SAVA | Smart Turn v3.2 | turn-1-mini (EN) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ar | 963 | 11.2 | 11.7 | 14.4 | 14.4 | 13.2 | – |
| de | 977 | 9.0 | 9.7 | 12.5 | 11.6 | 14.2 | – |
| en | 3902 | 19.5 | 18.7 | 20.5 | 20.7 | 22.9 | 18.7 |
| es | 1082 | 12.8 | 13.5 | 14.8 | 16.0 | 17.3 | – |
| fr | 958 | 8.2 | 8.2 | 8.6 | 9.1 | 10.6 | – |
| hi | 952 | 5.4 | 5.8 | 5.8 | 5.6 | 6.5 | – |
| id | 1145 | 13.6 | 12.8 | 14.7 | 15.4 | 15.9 | – |
| it | 833 | 10.4 | 11.1 | 13.2 | 14.1 | 15.2 | – |
| ja | 1050 | 9.5 | 9.8 | 9.9 | 8.5 | 11.2 | – |
| ko | 759 | 7.1 | 7.3 | 9.9 | 8.4 | 9.7 | – |
| nl | 847 | 10.1 | 9.2 | 12.5 | 11.9 | 13.4 | – |
| pt | 1047 | 10.0 | 10.7 | 11.7 | 12.7 | 13.1 | – |
| tr | 763 | 11.6 | 10.7 | 17.1 | 18.2 | 17.9 | – |
| zh | 952 | 11.0 | 11.3 | 11.8 | 16.0 | 13.2 | – |
| **mean of 14** | 16230 | 10.7 | 10.8 | 12.7 | 13.0 | 13.9 | – |

## Mean latency at 5% false cut-offs, ms

| lang | n spans | **v2** (ep1, dev pick) | v2 ep2 | v1 | SAVA | Smart Turn v3.2 | turn-1-mini (EN) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ar | 963 | 824 | 840 | 835 | 839 | 814 | – |
| de | 977 | 917 | 932 | 996 | 930 | 963 | – |
| en | 3902 | 1268 | 1276 | 1283 | 1299 | 1384 | 1169 |
| es | 1082 | 895 | 920 | 991 | 944 | 980 | – |
| fr | 958 | 787 | 809 | 824 | 814 | 873 | – |
| hi | 952 | 609 | 615 | 639 | 605 | 639 | – |
| id | 1145 | 915 | 918 | 920 | 934 | 945 | – |
| it | 833 | 967 | 992 | 1022 | 1010 | 980 | – |
| ja | 1050 | 786 | 810 | 807 | 807 | 837 | – |
| ko | 759 | 722 | 714 | 723 | 710 | 734 | – |
| nl | 847 | 884 | 830 | 922 | 860 | 884 | – |
| pt | 1047 | 828 | 830 | 845 | 860 | 836 | – |
| tr | 763 | 943 | 920 | 1018 | 983 | 1013 | – |
| zh | 952 | 891 | 901 | 940 | 1001 | 959 | – |
| **mean of 14** | 16230 | 874 | 879 | 912 | 900 | 917 | – |

## Mean latency at 10% false cut-offs, ms

| lang | n spans | **v2** (ep1, dev pick) | v2 ep2 | v1 | SAVA | Smart Turn v3.2 | turn-1-mini (EN) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ar | 963 | 630 | 622 | 666 | 678 | 636 | – |
| de | 977 | 552 | 588 | 690 | 662 | 706 | – |
| en | 3902 | 890 | 877 | 899 | 885 | 956 | 862 |
| es | 1082 | 685 | 674 | 740 | 725 | 769 | – |
| fr | 958 | 522 | 531 | 548 | 568 | 608 | – |
| hi | 952 | 480 | 504 | 511 | 502 | 532 | – |
| id | 1145 | 710 | 684 | 732 | 745 | 748 | – |
| it | 833 | 604 | 612 | 699 | 754 | 746 | – |
| ja | 1050 | 577 | 580 | 599 | 542 | 622 | – |
| ko | 759 | 436 | 478 | 584 | 572 | 586 | – |
| nl | 847 | 602 | 580 | 673 | 657 | 700 | – |
| pt | 1047 | 613 | 627 | 652 | 659 | 668 | – |
| tr | 763 | 651 | 626 | 751 | 811 | 779 | – |
| zh | 952 | 642 | 648 | 666 | 733 | 679 | – |
| **mean of 14** | 16230 | 614 | 616 | 672 | 678 | 695 | – |

## English cohorts, false cut-offs at 300 ms, %

| lang | n spans | **v2** (ep1, dev pick) | v2 ep2 | v1 | SAVA | Smart Turn v3.2 | turn-1-mini (EN) |
|---|---:|---:|---:|---:|---:|---:|---:|
| en_general | 400 turns, 850 holds | 23.5 | 23.5 | 29.4 | 37.0 | 35.2 | 22.6 |
| en_accented | 800 turns | 35.9 | 37.3 | 40.9 | 39.5 | 51.3 | 38.2 |
| en_short_turns | 1,088 turns | 49.3 | 48.9 | 52.4 | 55.3 | 54.8 | 60.7 |
| en | 3902 | 36.5 | 36.4 | 40.3 | 43.0 | 46.8 | 39.6 |

## AUC at the 0.2 s score point (x100)

| lang | n spans | **v2** (ep1, dev pick) | v2 ep2 | v1 | SAVA | Smart Turn v3.2 | turn-1-mini (EN) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ar | 963 | 83.8 | 82.6 | 78.6 | 76.6 | 76.0 | – |
| de | 977 | 87.8 | 87.1 | 81.7 | 86.7 | 81.0 | – |
| en | 3902 | 86.2 | 86.5 | 84.6 | 87.4 | 81.8 | 93.8 |
| es | 1082 | 87.4 | 86.8 | 85.2 | 83.6 | 77.6 | – |
| fr | 958 | 88.2 | 87.5 | 85.3 | 86.0 | 81.4 | – |
| hi | 952 | 83.1 | 80.9 | 74.8 | 81.9 | 71.9 | – |
| id | 1145 | 80.7 | 79.7 | 78.0 | 79.8 | 76.3 | – |
| it | 833 | 85.6 | 84.6 | 80.6 | 79.7 | 76.3 | – |
| ja | 1050 | 86.3 | 85.6 | 84.9 | 85.1 | 81.2 | – |
| ko | 759 | 88.8 | 87.3 | 83.0 | 86.9 | 84.2 | – |
| nl | 847 | 85.5 | 84.9 | 79.6 | 86.3 | 78.6 | – |
| pt | 1047 | 83.4 | 82.8 | 81.0 | 80.9 | 78.3 | – |
| tr | 763 | 84.8 | 84.6 | 76.5 | 78.2 | 73.8 | – |
| zh | 952 | 84.2 | 83.0 | 78.5 | 74.0 | 74.5 | – |
| en_general | 400 turns, 850 holds | 90.8 | 91.1 | 86.9 | 85.2 | 84.5 | 97.0 |
| en_accented | 800 turns | 86.9 | 86.7 | 84.4 | 89.7 | 80.7 | 95.3 |
| en_short_turns | 1,088 turns | 82.0 | 83.1 | 82.3 | 86.5 | 79.9 | 85.9 |
| **mean of 14** | 16230 | 85.4 | 84.6 | 80.9 | 82.4 | 78.1 | – |

Win condition (brief): EN general ≤ 22%: 23.5% → **not met**; EN pooled < 39.6%: 36.5% → met; 14-language mean < 36.5%: 28.3% → met; languages > 3 pts worse than v1: none → met.

v2 (ep1) lower than v1 in 14/14, than SAVA in 14/14, than Smart Turn in 14/14 languages (300 ms).

## Dev set (held out; used for selection)
Cut-offs at 300 / 600 ms mean-latency budget (%), AUC. Dialogue = HVB + ICSI (4,111 holds, 1,662 ends).

| | dialogue | HarperValley calls | ICSI meetings | smart-turn human AUC |
|---|---|---|---|---:|
| v1 | 72.4 / 39.3 / .673 | 82.7 / 57.9 / .618 | 73.7 / 36.6 / .659 | .982 |
| **v2 (ep1, shipped)** | **42.8 / 22.5 / .843** | 64.1 / 42.7 / .784 | 40.9 / 19.0 / .853 | .983 |
| v2 ep2 | 43.1 / 22.3 / .848 | 59.4 / 40.3 / .801 | 41.3 / 18.4 / .854 | .983 |

## AMI meetings (sealed test, clip protocol, 200 ms pause), AUC
| | AMI ihm (n=126) | AMI sdm (n=122) |
|---|---:|---:|
| v2 (ep1) | .628 | .540 |
| v2 ep2 | .627 | .541 |
| v1 | .530 | .508 |
| Smart Turn v3.2 | **.646** | **.610** |

## Sensitivity to a −90 dBFS noise floor (40 parity clips × 3 seeds)
| | mean \|Δp\| | p90 | max |
|---|---:|---:|---:|
| v2 (ep1) | .026 | .065 | .195 |
| v2 ep2 | .025 | .073 | .114 |
| v1 | .020 | .048 | .239 |

## Export parity (40 clips vs `parity_ref_pytorch.json`)
| | max \|Δp\| | mean \|Δp\| | decisions agree at 0.3574 |
|---|---:|---:|---|
| ONNX fp32 (onnxruntime CPU) | 9e-7 | 2e-7 | 40/40 |
| Core ML int8, CPU + Neural Engine (M-series Mac) | .0104 | .0027 | 40/40 |
| Core ML int8, CPU only | .0078 | .0026 | 40/40 |
| Core ML int8, ALL | .0082 | .0020 | 40/40 |
Rule: max |Δp| ≤ 0.03 and identical decisions on every clip more than 0.01 from the cut. At v1's old 0.12 cut one clip (w11, ref 0.117) sits within 0.01 and flips on CPU+NE; it is excluded by the rule. Details: `coreml/parity_coreml_mbp.json`, `onnx/parity_onnx.json`.

## Not evaluated
- No real-call backtest on private traffic for v2: tune the policy on your own traffic.
- On-device latency: about 22 ms median per decision on the Apple Neural Engine (M-series MacBook, 8 s window, Core ML int8), measured under heavy machine load; not a quiet-device benchmark.
