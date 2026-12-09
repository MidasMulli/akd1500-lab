# Learning on the AKD1500

Independent hardware experiments tracing how examples change stored connections and how those changes affect the chip's next response.

[![Two moments from the visual-memory film. Top: the mug is shown, the chip predicts plug adapter, 25 stored connections are replaced. Bottom: another view of the mug is recognized with 0 connections changed](docs/media/visual-memory-mug-crop.jpg)](https://x.com/NickLo641579/status/2127086273454125443)

**The experiment.** The AKD1500 first misclassified this mug as a plug adapter. The host supplied the teaching label "mug", and the chip's on-chip learner replaced 25 stored connections. A later view of the same mug, from the same session, was recognized, and that query changed zero connections.

**The limits.** The host chose every teaching label. Across all 120 same-session queries the chip was right 80 times (66.7%), below the 70% bar set in advance. On 60 later-session views it was right 27 times before the labelled updates and 44 times after. The film is a schematic replay of five selected events from 520.

**[Watch the experiment](https://x.com/NickLo641579/status/2127086273454125443)** · **[Inspect the recorded evidence](docs/VISUAL_MEMORY_EVIDENCE.md)**

Frames from [CORe50](https://vlomonaco.github.io/core50/) by Vincenzo Lomonaco and Davide Maltoni, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Where to go

- **[Explore the recordings](docs/RECORDINGS.md)**: films, the interactive Network Explorer, the November atlas release and the recorded replays. No chip needed.
- **[Reproduce a result](docs/REPRODUCING.md#quick-start-without-hardware)**: install, run the replay, run the tests, hardware requirements and evidence downloads with hashes.
- **[Browse the research index](docs/RESEARCH_INDEX.md)**: every study, including negative results and failed gates, and what has been published since November 16.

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
- Its step time is load-immune. With a TensorRT ResNet-50 saturating the GPU and two CPU workers running, the chip's per-step time moved +0.03 ms at p99.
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
