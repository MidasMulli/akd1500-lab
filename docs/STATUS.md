# Current research status, December 18, 2026

This page separates physical results, numerical references and unbuilt ideas. Closed scientific campaigns remain closed; publishing their evidence does not authorize another hardware run.

## December 2026 results on physical AKD1500 (through December 18)

- **Self-timed and self-labelled live Pong learning (Dec 3, SELF1 + SELF1_LOAD):** With learning on continuously and a constant class, the AKD1500 edited memory only on the 2 post-miss cue frames (2,338/2,338 + 868/868 payloads exact, 32/32 banks exact, 0 late) and reached 8/8 returns vs 0/8 without the cue, matching host-taught Stage B. Under heavy GPU+CPU load at SCHED_FIFO 50, both the chip (780 us) and a matched CPU twin (9.8 us) held 60 Hz with 0 late ticks (no deadline advantage at this small size).
- **Closed-loop PX4 flight, GPU-load timing and 9-size sweep (Dec 8 to 9):** Sealed simulated PX4 obstacle-course sessions (physical chip in the loop) produced 216,015/216,015 exact chip outputs with 0 late ticks; under GPU+CPU load the chip moved +0.03 ms at p99 while Jetson CPU cores slowed 1.354x. Across 1.8M to 102M MAC (91 KB to 5.67 MB), single-pass host-RAM staging ran exact up to 5.67 MB at a 3 to 4x per-MAC cost, and one in-process CPU core stayed faster at every tested size (0.27 vs 0.51 ms on the flying pilot). Two drones shared one chip at 15 Hz each with 32,545/32,545 exact outputs and 0 dropped ticks (B1R2).
- **In-flight on-chip drift and per-room learning (Dec 11, 14, 18):** Putting one or two isolated learning memories beside the flight pilot in a single resident program raised simulated PX4 completion across unseen courses (physical chip in the loop, no real aircraft): single drone +0.267 (49/90 vs 25/90, FL2D), two drones on one chip +0.385 / +0.365 (69/96 vs 32/96 and 65/96 vs 30/96, FL2E), and one house sentry drone with two separate room memories +0.267 (17 of 60 [0.283] vs 1 of 60 [0.017], 11 better / 9 tied / 0 worse, 45,276/45,276 + 1,561/1,561 exact, Dec 18). Host builds lean inputs and selects room/drone memory context; compared against learning-off chip.
- **Visual encoder + memory in one program (Dec 16, E5p):** 7/10 live MacBook camera views right (28/28 exact) and 303/360 on 400 held-out CORe50 photos vs 233 for the older V4 encoder (p = 0.014, 2,080/2,080 exact). Later-session re-learning gave 46/60 with or without lessons.
- **House sentry patrol beside Nano GPU VLM to Meta Ray-Ban Display glasses (Dec 17):** 59/60 simulated patrols summed across four sessions (30 + 10 + 9 + 10) (33,616/33,616 exact, chip time moved <= 0.003 ms while Qwen2.5-VL 3B described rooms); living-room person flagged 6/6 with 0/44 false alarms.
- **Physical drone build ordered (Dec 18):** Holybro X500 V2 + Pixhawk 6C + Jetson Orin Nano Super + M.2 AKD1500 + OAK-D Pro + H-Flow checked on paper before parts arrive; nothing built or flown yet.

See the [two-month synthesis](https://midasmulli.github.io/lab-notebook/entries/2026-12-18-akd1500-what-two-months-on-silicon-showed/) and full [research index](RESEARCH_INDEX.md).

## November 2026 results on physical AKD1500 (archived November 16)

- **Label-free learning from stored inputs:** one native learning layer produced the memories and full-panel scores behind 63.6–69.0% balanced atlas agreement, versus 18.3–23.1% with unchanged memory. The host encoded profiles and classified from chip scores using a fixed 60-label budget. Conventional software controls scored higher. One continuous capture repeats a prior run exactly.
- **Four-observation prediction:** on six synthetic streams, a fixed on-chip history and error circuit opened teaching only on the first error for each of two changed rules. Always-teach opened 48 gates. Gating and history controls establish which parts of the circuit mattered on those streams.
- **Connected learning:** all four learner banks changed connections on all 64 inputs in the all-learning session. Freeze controls preserved the frozen banks, and a change to the final fixed encoder changed fourth-bank output and the edited record as predicted. Every bank received the same external teaching label.
- **MechDog vision scoring:** the physical scorer replayed 309 saved frames and matched 618 host selections against the reference. A separate stationary live check cleared a known brown-box site when the box was removed. Acquisition of a relocated object and any use of the visual decision for motor control remain open; the saved finder missed five of 239 protected requests.

[Full November findings and downloads](NOVEMBER_2026.md).

## October 28 baselines

## Native managed image memory

Four12 × 8 silhouettes are stored as native pixel-value connections. A learned source checker regulates updates; partial cues retrieve the stored pixels. Primary and held-mask final exact recall are131/132 each. Held masks reuse the same objects, initialization and teaching sequence. The strong task-level CPU model passes316/316 queries in each cohort. Allocation/pixel addresses and presence teaching remain externally supplied.

[Study report](../studies/20261027-silhouette-managed-memory/REPORT.md) and [read-only explanation of the displayed abstention](../studies/20261027-silhouette-managed-memory/RODNEY_ABSTENTION_REVIEW_20261028.json). Its unique best car match scored10 on the quantized cue path; the preset cutoff required11. The source checker was not vetoing that read.

## First AKD/world-model retention study

The frozen model supplies h0/h5 states from a short actual observation. A frozen host PCA/bin encoder combines h0,h5,their difference and commanded program. No physics-setting, gain or scene-ID label enters the recall key. Later outcome labels teach associations; the host combines recall with model probabilities using the fixed75/25 rule.

Native all-outcome DEV K4 recall is64/64 returned queries across eight associations. A separate error-only DEV K2 test corrects16/16 changed-physics return forecasts versus0/16 for A-only frozen. Fresh selected native HELD K2 also reaches16/16. Adaptive CPU and native trained-on-A+B-then-frozen controls pass. Counts are cached repeated queries, not independent new scenes.

The v2/v3/v4 failed cohorts remain part of the ancestry; the sparse-magnitude cohort is the fourth fresh cohort in that sequence, not four independent successes. [Full report](../studies/20261028-wm-sparse-magnitude/REPORT.md) and [input-label audit](../studies/20261028-wm-sparse-magnitude/RODNEY_SETTING_LABEL_REVIEW_20261028.json).

## Causal Nano GPU stream with32 content records

Five physical sessions completed32,580 forwards and28,200 native device-buffer feedback windows. Every output, both learned RAMs, input/feedback descriptor and fixed-bank state passed its saved checks. The model's weights and encoder remained fixed; GPU fp32/TF32-off was qualified, while BF16 had an encoded-key mismatch and was rejected.

- DEV selected native:16/16 second-encounter forecasts, versus1/16 each actual native all-admit and matched-frozen control. This corrects15 model errors and retains16/16 earlier admitted corrections.
- HELD selected native:16/16 versus2/16 world-model/software references, correcting14 errors and retaining15/15 earlier admitted corrections. Only the selected arm was physically run on HELD.
- Strong adaptive CPU controls pass. DEV endpoint labels are15 neither and1 goal; this imbalance limits the challenge. Original-physics harm and earlier-memory retention are separate endpoints.
- K32 CPU diagnostic:29/29 old corrections retained, but only3/32 new forecasts correct, unchanged from the model. Full-memory replacement is unresolved.
- Unfiltered new-scene DEV:128 episodes,124 queries and4 observed-terminal skips. Every key was distinct, memory had0hits, and forecasts equaled the world model. **Usefulness gate failed.** No N HELD/native expansion or post-failure refit was admitted.

[Native DEV comparison](../studies/20261028-wm-stream-overnight/NATIVE_DEV_COMPARISON.json), [class balance](../studies/20261028-wm-stream-overnight/ENDPOINT_CLASS_BALANCE.json), and [stream report](../studies/20261028-wm-stream-overnight/REPORT.md). One zero-consumer-row startup failure and its bounded wait-only repair are preserved.

## Replacement proposal: software only

Two fixed seeds passed128 reference replacements while protecting all31 other record states after each update. A smaller three-arm circuit witness matched Python/C++ outputs and both full RAMs for3,168 forwards. SDK 2.19.3 accepted a virtual32-class configuration. Those are different checks, not128physical replacements. Both build-path failures are preserved.

The synthetic schedule/class label still supplies the destination. A native selector is not built or admitted. A five-record native allocation-pointer design is assessed only. Similarity-based useful recall is the first recommended next mechanism, followed by native replacement and a fresh integrated stream. [Proposal](../proposals/20261028-blind-replacement-source/README.md).

## Claim boundaries

No result here establishes speed/energy superiority, CPU-inexpressible computation, arbitrary unseen-physics recognition, autonomous host-silent operation, fresh closed-loop action selection or power-cycle persistence. Native connection learning, host encoding/teachers/clocks, forecast fusion, measured outputs and derived/schematic visuals are stated separately. The buffer's device-visible address is not by itself proof of its physical SRAM location.
