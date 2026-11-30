# Explore the recordings

Everything here runs from recorded data. No chip, SDK or account is needed.

## Films and figures

| Recording | What it shows | Boundary |
|---|---|---|
| [Visual-memory film](https://x.com/NickLo641579/status/2127086273454125443) | A mug misclassified, then 25 stored connections replaced, then recognized from another view | Schematic replay of 5 selected events from 520. [Evidence note](VISUAL_MEMORY_EVIDENCE.md) |
| [Convolution filters figure](../evidence/spatial-composition-20261129/README.md) | Two learned part filters, a supplied directional filter, and two attempts to teach their relation | The relation was not learned. [Counts and hashes](../evidence/spatial-composition-20261129/MANIFEST.sha256) |
| [November atlas film](https://github.com/MidasMulli/akd1500-lab/releases/download/research-20261116/AKD1500_atlas_live_1080p60.mp4) | The chip learns from 8,192 saved, unlabelled encoded profiles, then scores 9,511 cells with learning off | The host encodes inputs, names records using 60 examples and draws the atlas. Agreement with the atlas labels was 69.0%, with classes and sections weighted equally. [Release](https://github.com/MidasMulli/akd1500-lab/releases/tag/research-20261116) |

The [November evidence release](NOVEMBER_2026.md) also covers prediction-error gated teaching, four connected learning banks, and the AKD scoring path on MechDog. Each result has a specific boundary.

## Interactive replays

| Replay | What you get |
|---|---|
| [Network Explorer](../instruments/explorer/README.md) | Orbit, inspect stored connections, scrub measured events and compare controls. Start it as shown in the [quick start](REPRODUCING.md#quick-start-without-hardware) |
| [World-model memory replay](../demos/world-model-memory/README.md) | A 32-record stream study, measured responses and edits, and reconstructed simulator scenes |
| [Image-memory replay](../demos/image-memory/README.md) | Four stored silhouettes, partial-cue recall and native source-gated revision |

## What the visuals mean

- Returned response bits and stored connection changes come from captured chip output and RAM.
- Input overlaps and intermediate activity are derived from actual inputs and captured state.
- Geometry, glow, camera movement and replay timing are schematic. These are not electrical spike traces or a physical die layout.
- World-model scene images are deterministic reconstructions matched to the recorded queries. The model's decoder artifacts remain visible. The AKD stores compact descriptors and outcomes, not these images.

[Current findings and limits](STATUS.md) · [Evidence and downloads](REPRODUCING.md)
