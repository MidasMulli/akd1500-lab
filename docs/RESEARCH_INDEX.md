# Research index

Start with [current findings](STATUS.md), then inspect the study-specific records. Passing execution is distinct from a useful scientific result.

| Record | Scope |
|---|---|
| [November research release](NOVEMBER_2026.md) | Recorded native label-free training and scoring, synthetic prediction-error teaching, four connected learning banks, and MechDog patch scoring |
| [20261027-native-memory-fabric](../studies/20261027-native-memory-fabric/REPORT.md) | Closed native study with controls and stated limits |
| [20261027-native-separation](../studies/20261027-native-separation/REPORT.md) | Closed native study with controls and stated limits |
| [20261027-repeated-native-memory](../studies/20261027-repeated-native-memory/REPORT.md) | Closed native study with controls and stated limits |
| [20261027-silhouette-managed-memory](../studies/20261027-silhouette-managed-memory/REPORT.md) | Closed native study with controls and stated limits |
| [20261028-wm-retention-v2](../studies/20261028-wm-retention-v2/REPORT.md) | Failed intermediate cohort; preserved as ancestry |
| [20261028-wm-retention-v3](../studies/20261028-wm-retention-v3/REPORT.md) | Failed intermediate cohort; preserved as ancestry |
| [20261028-wm-retention-v4](../studies/20261028-wm-retention-v4/REPORT.md) | Failed intermediate cohort; preserved as ancestry |
| [20261028-wm-sparse-magnitude](../studies/20261028-wm-sparse-magnitude/REPORT.md) | Closed native study with controls and stated limits |
| [20261028-wm-stream-overnight](../studies/20261028-wm-stream-overnight/REPORT.md) | Closed native study with controls and stated limits |

## Published since November 16

Each entry states what was measured and what it does not show. The detailed receipts for these runs are held in the lab record and are not yet part of this repository. Counts are as recorded in those receipts. Rows marked receipts-not-public summarize internal reports; public evidence bundles follow.

| Result | Measured | Boundary |
|---|---|---|
| [Visual memory, mug film](VISUAL_MEMORY_EVIDENCE.md) | After a wrong prediction and a host-supplied label, 25 stored connections were replaced. A later same-session view was recognized with 0 changes. Same-session recall was 80 of 120 and missed its 70% bar | One seed and cohort. Five selected events from 520. Later-session mug views were 3 of 6 before updates and 1 of 6 after |
| [Convolution filters: spatial composition](../evidence/spatial-composition-20261129/README.md) | Both part filters learned (9 taps each). A host-installed directional filter scored 7 of 7 positives and 0 of 37 negatives | The relation was not learned in either of two attempts. 43 post-lesson queries were never issued. The directional filter is supplied, not learned |
| Mario, World 1-1 at 60 Hz, receipts-not-public | The physical chip's scores selected the actions for one standard-start route to the flag at tick 1,078. All 1,078 frame ticks and 90 commands were on time. The chip returned all 8,640 scores exactly | The host installed 90 labelled examples from a demonstration. Zero learning pulses during play. One start, one course. Altered starts and gameplay learning are open |
| Two learned patterns present at once (F16 presence), receipts-not-public | 88 of 88 returned payloads matched. Two learned patterns activated independent outputs, and both fired on the joint scene | The host selects, masks and restores learner slots. Related runs repeatedly captured only a fragment of the lesson. Synthetic patterns |
| Temporal memory, receipts-not-public | A prior input A selected one record and a prior input B selected another with identical current input. A second intact lesson retained A, and both records recalled | One synthetic setting. A lesson with erased history changed a stored record. No claim about arbitrary delays or generalization |
| Pong, two cores, receipts-not-public | Two cores supplied 188 on-time paired decisions in a frozen match. One core separately learned and retained two engineered corrections in both orders | The host installed the match checkpoints. Corrections were selected local moves. Accuracy on untaught cases went from 10 of 23 to 5 of 23. Protected recruitment on the CPU failed and that approach closed |
| Pong, live learning, Stage A, receipts-not-public | After two labelled lessons the paddle returned 16 of 16 first serves in live 60 Hz rallies (40 returns, every rally reached the 2 s cap). The learning-off sham returned 0 of 16 and swapped labels 2 of 16 | The chip learned two cue-to-action links. The comparison cues are fixed by design. A pass shows the chip reproduced the forecast decisions on time, which is not separable from a replay of those decisions. One paddle against a wall |
| Pong, live learning, Stage B (rerun), receipts-not-public | An untrained paddle returned 0 of 8 first serves. After two of its own misses triggered lessons, it returned 8 of 8 on both later blocks. The sham stayed at 0 of 8 and the swapped-label arm reached 1 of 8 | The teacher label is computed from the miss geometry. Designed comparator cues, one paddle against a wall. The first attempt stopped on a timing slip of 2.28 ms against a 2.0 ms limit. The rerun completed all three arms, with one tick at 1.36 ms, under the limit |
| [Closed-loop control: a simulated drone](https://midasmulli.github.io/lab-notebook/entries/2026-12-05-akd1500-flies-a-simulated-drone/), receipts-not-public | The chip scored nine steering moves 15 times a second from a small depth image and the drone took the top one. On the same 10 unseen courses the first version completed 8 and the second 9. All 5,006 and 5,683 chip outputs matched the software copy, with 0 late steps | Simulated world and depth camera. Trained off the chip, learning off. Ten courses is a small sample: the software rates are 0.82 and 0.86 on 100 courses. No advantage over a CPU is shown |
| [Scale: a 1.5 million neuron network on recorded EEG](https://midasmulli.github.io/lab-notebook/entries/2026-12-05-akd1500-full-chip-eeg/), receipts-not-public | The network used 31 of 32 processing units plus the input block in one pass. All 531 outputs matched the software model, at 89 ms a frame one at a time and 51.5 frames per second with frames queued | The larger network did not detect seizures better than a small one (63% against 58% across 19 unseen patients, software). Slower than the Jetson CPU and GPU on this network. One recording chosen for the film. Not a medical device |
| PX4 autopilot with the chip in a live loop (R1 and P4 gates), receipts-not-public | Two independently trained and quantised pilots flew PX4 software-in-the-loop obstacle courses with the autopilot, relay and chip on one Jetson Orin Nano: 316 and 80 flights; 135,264 of 135,264 and 40,119 of 40,119 chip outputs were bitwise equal to the Akida software forward; 0 late control ticks in either session. Completion was 0.380 chip / 0.266 software and 0.550 / 0.450. | Simulated physics and perfect depth; a small 24x32x3 pilot on 5 of 32 units. Completion differences are descriptive, since the outputs are identical. An earlier "about 1 ms faster than a CPU" compared against a localhost RPC software path: run in-process, the same software forward matches the chip (0.60 ms), and ONNX Runtime on one CPU core takes 0.27 ms. |
| Chip timing under Jetson GPU and CPU load, receipts-not-public | With a TensorRT ResNet-50 saturating the GPU plus two CPU workers, the chip's per-step time moved +0.03 ms at p99 and all 40,632 outputs stayed bitwise equal. The same load ran the Jetson's CPU cores 1.354x slower (GPU-driven; the OS still reported full clock), and running the pilot on the CPU cost the GPU workload 0.6% of its throughput. | One registered row failed: the kernel-log continuity check, because root-run tegrastats under load floods the log (reproduced without the card). Small network; no power measured. |
| Crossover sweep, phase A (no chip run yet), receipts-not-public | On one CPU core, this network family costs about 10 ms per 100 million multiply-accumulates, 15-30% more under GPU load; the chip maps it in one pass up to about 100 million (27 units). | The chip's latency on the larger variants is not yet measured, so no crossover is claimed. Two larger variants did not map in one pass because of the layout, not the chip. |

## October baselines

| Study | Result | Boundary |
|---|---|---|
| Native image memory | Primary final recall 131/132; held-mask confirmation 131/132; misleading updates leave content RAM unchanged | Four preassigned 12 x 8 silhouettes; same objects and initialization; source-quality and pixel teaching supplied externally |
| First world-model retention | Eight associations across four situations and two settings; 64/64 repeated return queries correct | Cached selected contexts, exact descriptor recall; native trained-on-both frozen control also passes |
| Causal Nano GPU stream | Native selected memory 16/16 on the held second encounter versus 2/16 for the world model; 14 errors corrected | Selected recurring simulator contexts; host encoding, clocks and forecast mixing; held controls are software references |
| New-scene screen | **Failed:** 124 distinct keys, 0 memory hits, no forecast improvement | No held or native expansion after failure |
| Replacement feasibility | 128 reference replacements protect the other 31 records; independent C++ circuit checks pass | **Software and compiler only:** supplied class labels choose victims; native allocator is unbuilt |

[Detailed status and ancestry](STATUS.md) include all native controls, original-physics checks, class imbalance, capacity limits and preserved failures.

[Earlier complete research record](history/through-20261025.md) · [source-only replacement proposal](../proposals/20261028-blind-replacement-source/README.md) · [versioned evidence bundles](REPRODUCING.md).
