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

## What the visuals mean

- Returned response bits and stored connection changes come from captured chip output and RAM.
- Geometry, glow, camera movement and replay timing are schematic. They are not electrical spike traces or a die layout.
- No speed or energy advantage is established by any result here. Each result has its own stated boundary.

[Roadmap](ROADMAP.md) · [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
