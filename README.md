# Learning on the AKD1500

Independent hardware experiments tracing how examples change stored connections and how those changes affect the chip's next response.

[![Two moments from the visual-memory film. Top: the mug is shown, the chip predicts plug adapter, 25 stored connections are replaced. Bottom: another view of the mug is recognized with 0 connections changed](docs/media/visual-memory-mug-crop.jpg)](https://x.com/NickLo641579/status/2127086273454125443)

**The experiment.** The AKD1500 first misclassified this mug as a plug adapter. The host supplied the teaching label "mug", and the chip's on-chip learner replaced 25 stored connections. A later view of the same mug, from the same session, was recognized, and that query changed zero connections.

**The limits.** The host chose every teaching label. Across all 120 same-session queries the chip was right 80 times (66.7%), below the 70% bar set in advance. On 60 later-session views it was right 27 times before the labelled updates and 44 times after. The film is a schematic replay of five selected events from 520.

**[Watch the experiment](https://x.com/NickLo641579/status/2127086273454125443)** · **[Inspect the recorded evidence](docs/VISUAL_MEMORY_EVIDENCE.md)**

Frames from [CORe50](https://vlomonaco.github.io/core50/) by Vincenzo Lomonaco and Davide Maltoni, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Where to go

- **[Lab notebook](https://midasmulli.github.io/lab-notebook/)**: dated entries with live captures, controls, limits and corrections (also available as an [Atom feed](https://midasmulli.github.io/lab-notebook/feed.xml)).
- **[Explore the recordings](docs/RECORDINGS.md)**: films, the interactive Network Explorer, the November atlas release and the recorded replays. No chip needed.
- **[Reproduce a result](docs/REPRODUCING.md#quick-start-without-hardware)**: install, run the replay, run the tests, hardware requirements and evidence downloads with hashes.
- **[Browse the research index](docs/RESEARCH_INDEX.md)**: every study, including negative results and failed gates, and what has been published since November 16.

## Recent hardware results (December 1-18, 2026)

Every run below was pre-registered, checked against independent software replays from the chip's raw logs, and recounted separately. Detailed receipts for December runs are held in the lab record (see the [research index](docs/RESEARCH_INDEX.md) for full counts and boundaries; public evidence bundles follow).

| Date | Study | Measured result | Stated boundary |
|---|---|---|---|
| Dec 18 | [Two-month AKD1500 synthesis](https://midasmulli.github.io/lab-notebook/entries/2026-12-18-akd1500-what-two-months-on-silicon-showed/) | Cross-arc summary separating proven autonomous plasticity mechanisms, simulated closed-loop flight wins, documented misses, steady timing under GPU load, and where an idle CPU still wins speed | Summary of closed Oct 14 to Dec 18 runs; no new hardware session, no calibrated card-only power claim. |
| Dec 18 | [Two room-specific learning memories in simulated sentry flight](https://midasmulli.github.io/lab-notebook/entries/2026-12-18-akd1500-two-room-memories-in-flight/) | One program held the sentry pilot and two isolated room memories (dining and living): 17 of 60 (0.283) simulated patrols completed with learning on vs 1 of 60 (0.017) off (+0.267, 95% CI +0.150 to +0.383; 11 better, 9 tied, 0 worse); 45,276/45,276 pilot outputs and 1,561/1,561 learning steps exact | Simulated PX4 houses with room-specific velocity drift; host builds lean inputs and selects room memory per tick; compared against learning-off chip, not a software estimator; no power or speed claim. |
| Dec 18 | [Physical Holybro X500 V2 drone pre-build check](https://midasmulli.github.io/lab-notebook/entries/2026-12-18-x500-drone-for-the-akd1500-checked-before-the-parts-arrive/) | Parts ordered for a real indoor drone carrying Pixhawk 6C, Jetson Orin Nano Super + AKD1500, OAK-D Pro and H-Flow; wiring, mass, CG and clearances verified on paper | Parts ordered, pre-arrival only; nothing built or flown yet. |
| Dec 17 | [Sentry patrol to Meta Ray-Ban Display glasses](https://midasmulli.github.io/lab-notebook/entries/2026-12-17-akd1500-flies-a-sentry-patrol-to-meta-glasses/) | Across four chip sessions, AKD1500 finished 59 of 60 patrols (30/30 unseen houses + 29/30 showcase patrols; 33,616/33,616 decisions exact, 0 late steps) while Nano GPU ran Qwen2.5-VL 3B room checks (+0.01 to +0.02 ms transport cost, chip compute moved <= 0.003 ms); person in living room flagged 6/6 with 0/44 false alarms | Simulation at 0.6x real time and 0.1x sensor noise; photos are renders, one person pose/spot in daylight, leading yes/no prompt; pilot never sees the person; one lamp clip still logged 5 rooms checked; two VLM description errors and 38 late Wi-Fi timeouts; no power or speed claim. |
| Dec 16 | [Live laptop camera + 400-photo test (E5p)](https://midasmulli.github.io/lab-notebook/entries/2026-12-16-akd1500-learns-desk-objects-from-a-laptop-camera/) | Encoder + learning memory in one program: 7 of 10 live views right (28/28 chip steps exact; white-mug misses were 50-50 and 49-49 list-order ties); 303 of 360 on 400 held-out CORe50 photos vs 233 for V4 (ahead on 8 of 10 objects, p = 0.014; 2,080/2,080 steps exact) | One person, 10 fixed names, no ground-truth labels on live frames; later-session new lessons did not improve that session's score (46/60 with or without). No power or speed claim. |
| Dec 14 | [Two PX4 drones each learn hidden drift (FL2E)](https://midasmulli.github.io/lab-notebook/entries/2026-12-14-akd1500-two-drones-each-learn-their-own-drift/) | One AKD1500 ran one pilot and one learning memory per drone over 32 unseen courses: drone A 69/96 passes vs 32/96 off (+0.385, 95% CI +0.271 to +0.510), drone B 65/96 vs 30/96 (+0.365, +0.250 to +0.490); 329,987/329,987 pilot outputs and 14,497/14,497 learning steps exact | Simulation, one drift type (0.6 m/s); host encodes lean frames and routes per drone; compared against learning-off chip, not a tuned software estimator; drones do not coordinate. |
| Dec 11 | [Single PX4 drone learns hidden drift in flight (FL2D)](https://midasmulli.github.io/lab-notebook/entries/2026-12-11-akd1500-learns-a-hidden-drift-in-flight/) | 49/90 passes finished with on-chip learning vs 25/90 off (+0.267, 95% CI +0.133 to +0.389), present on pass 1 (0.533 vs 0.200); 144,341/144,341 pilot outputs and 6,240/6,240 learning steps exact | Simulation, one drift type; host encodes lean and converts chip counter to trim; compared against learning-off chip. |
| Dec 11 | [Two PX4 drones, one chip (B1R2)](https://midasmulli.github.io/lab-notebook/entries/2026-12-11-akd1500-flies-two-drones-at-once/) | One AKD1500 served both drones at 15 Hz each: 32,545/32,545 outputs exact, 0 dropped ticks, chip busy about 3.7% of each tick (median 1.67 ms/decision); both finished 6/20 fresh courses | Simulation at 0.75x speed; uncoordinated passing (1 contact, 2 near misses in 10 meetings); completion gap vs software is descriptive. |
| Dec 7 | [Crosswind correction kept in on-chip memory](https://midasmulli.github.io/lab-notebook/entries/2026-12-07-akd1500-keeps-a-crosswind-correction-in-its-memory/) | Frozen colour pilot + learning memory on chip: 6/10 unseen courses completed vs 0/10 with memory unwritten (0.75 vs 0.09 of 100 in software), every chip output exact | Simulated world, pre-rendered position-checked frames; host chose which memory to switch from drift. |
| Dec 6 | [Simulated drone flown from colour camera only](https://midasmulli.github.io/lab-notebook/entries/2026-12-06-akd1500-flies-from-a-colour-camera/) | 8 of 10 unseen courses from two colour frames + velocity (no depth input at inference); 5,037/5,037 chip outputs exact (0.82/100 in software) | Simulated world, trained off chip, learning off, depth used as training-only auxiliary task. |
| Dec 5 | [Full-chip 1.5M-neuron EEG check](https://midasmulli.github.io/lab-notebook/entries/2026-12-05-akd1500-full-chip-eeg/) | 31 of 32 processing units, 531/531 outputs exact (89 ms/frame single, 51.5 frames/s queued) | Slower than Jetson CPU and GPU on this network; 63% seizure detection across 19 unseen patients vs 58% for a network 75x smaller. Not a medical device. |
| Dec 3 | [Chip decides when and what to learn in 60 Hz Pong (SELF1)](https://midasmulli.github.io/lab-notebook/entries/2026-12-03-akd1500-decides-when-and-what-to-learn-pong/) | Learning kept on continuously at constant class: chip edited memory only on the 2 post-miss cue frames (2,338/2,338 + 868/868 payloads exact, 32/32 banks exact, 0 late) and reached 8/8 returns vs 0/8 control | Compiled miss-cue wiring, one paddle against a wall; under heavy GPU+CPU load both chip (780 us) and matched FIFO-50 CPU twin (9.8 us) held 60 Hz (no deadline advantage). |
| Dec 2 | [Live time-lapse cell classification + screening plate](https://midasmulli.github.io/lab-notebook/entries/2026-12-02-akd1500-watches-cells/) | Every boxed cell classified as frames arrived beside a decoding 4B LLM, all outputs exact; separately scored 19,224 held-out nuclei in 30 s | Recorded frames, expert-drawn boxes, one dish per condition. |
| Dec 1 | [Raw Mario frames, empty memory to flag at 60 Hz](https://midasmulli.github.io/lab-notebook/entries/2026-12-01-akd1500-mario-empty-memory-own-eyes/) | Raw frames through the chip's vision layers into an empty learning memory; cleared World 1-1 on attempt 33 after 32 on-chip lessons at 60 Hz | Pre-trained vision layers, fixed host trial-and-error rule, one deterministic level. |
| Dec 1 | [Jetson GPU + 4B LLM concurrency](https://midasmulli.github.io/lab-notebook/entries/2026-12-01-akd1500-llm-concurrency/) | Vision network at 155 frames/s beside a decoding 4B LLM cost about 0.3% decode speed on the AKD1500 vs 6.7% on the GPU (and 0.0% vs 13.8% beside a synthetic GPU job); later driver update cut host CPU cost to about 0.09 of one core | One Jetson Orin Nano, one 4B model, recorded game frames; no power measured. |

## A separate result: convolution filters

[<img src="evidence/spatial-composition-20261129/spatial-composition-portrait.png" alt="Three stacked panels: the two learned part filters, the supplied directional filter recognizing the six held-out translations, and the connection left after each attempt to teach the relation" width="560">](evidence/spatial-composition-20261129/README.md)

**The chip learned both parts. Teaching their spatial relationship remains open.**

This is a different experiment from the mug film, on synthetic 16 x 16 scenes. The chip learned a nine-tap filter for each of two parts. A directional filter that the host installed by hand, with learning off, recognized all six held-out translations (7 of 7 positives, 0 of 37 negatives). Two attempts to have the chip learn that relation each ended with one tap, and the B tap was not captured. The 37 quiet negatives tested the host-supplied filter. The 43 post-lesson queries that would have tested a learned one were never issued. [Evidence note, counts, recount and file hashes](evidence/spatial-composition-20261129/README.md)

## Flying PX4 with the AKD1500 in the loop (December 7-9, 2026)

**A PX4 autopilot and an AKD1500 pilot flew simulated obstacle courses together on one Jetson Orin Nano, and every chip decision matched the software forward bit for bit.** Two independently trained and quantised pilots each flew a sealed, reviewed, single-attempt session. Chip outputs were checked against the Akida software forward on every logged input, and two separate agents recounted every result from the raw logs.

| Session | Flights | Chip outputs equal to software | Late control ticks | Completion, chip / software (descriptive) |
|---|---:|---:|---:|---|
| R1 gate, pilot R0 (Dec 8) | 316 | 135,264 / 135,264 | 0 | 0.380 / 0.266 |
| P4 gate, pilot P3-BASE (Dec 9) | 80 | 40,119 / 40,119 | 0 | 0.550 / 0.450 |
| Load gate, R0 under GPU + CPU load (Dec 9) | 80 | 40,632 / 40,632 | 0 | 0.475 / 0.400 |

Completion differences between chip and software are descriptive. The outputs are identical, so a difference can only come from timing or run-to-run chaos. Courses, physics and depth are simulated (PX4 SIH, perfect depth). The pilot is small: a 24x32x3 input on 5 of the chip's 32 units.

**What the chip does and does not buy at this size.**
- Its step time stayed flat under load. With a TensorRT ResNet-50 saturating the GPU and two CPU workers running, the chip's per-step time moved +0.03 ms at p99.
- The same load made the Jetson run its CPU cores about 26% slower. A memory-free arithmetic loop took 1.354x as long while the OS still reported full clock; GPU load alone gave 1.18x. Any CPU-resident pilot inherits that.
- **Correction to our own early reading:** the software comparison arm in these gates reached the Akida software forward through a localhost RPC hop. Run in-process, the same forward takes 0.60 ms with the GPU busy, the same as the chip, and ONNX Runtime on one CPU core takes 0.27 ms. So "the chip is about 1 ms faster per step" compared the chip with our RPC software path, not with a well-integrated CPU.
- One registered row failed: the load gate's clean-session check could not prove continuity of the kernel log, because root-run tegrastats under load floods it (reproduced without the card). The persistent journal shows no fault line. The row stays failed as registered.

**Network size sweep (December 9).** Nine sizes of the pilot network, from 1.8 to 102 million multiply-accumulates (programs of 91 KB to 5.7 MB), ran on the chip and matched the software forward bit for bit. All nine ran with the engine's working memory staged in host RAM, which programs above about 1 MB need; the two smallest also ran without it, for comparison.
- On this network family and layout the chip was slower than one CPU core at every size: 0.51 vs 0.28 ms for the flying pilot, and 75-78 ms vs 13-15 ms at about 100 million multiply-accumulates with host staging (CPU times with the GPU busy; 10-11 ms idle). Host staging cost 3-4x against the RAM-staged path on the two sizes measured both ways.
- The chip path used less host CPU at every size, about 2-3x less per inference than the CPU forward, mostly time spent polling for the result. At a 15 Hz control rate that frees under 5% of one core for the sizes that fit the 66.7 ms tick; the three largest did not fit it.
- These are properties of this network family, its layout (5 to 27 of the chip's units) and the staging path, not limits of the chip.

**Where the pilots are limited.** In simulation the pilots are capped by their teacher (it fails mostly on narrow slots), by the quality and timeliness of the velocity estimate they receive (a perfect velocity delivered 200 ms late drops completion from 0.51 to 0.07), and by loop latency. A larger student network did not fly better. These are limits of this training setup, not of the chip.

Receipts for these runs are held in the lab record and are not yet part of this repository; each run has a row in the [research index](docs/RESEARCH_INDEX.md). No power or energy is measured or claimed.

## What the visuals mean

- Returned response bits and stored connection changes come from captured chip output and RAM.
- Geometry, glow, camera movement and replay timing are schematic. They are not electrical spike traces or a die layout.
- No speed or energy advantage is established by any result here. Each result has its own stated boundary.

[Roadmap](ROADMAP.md) · [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
