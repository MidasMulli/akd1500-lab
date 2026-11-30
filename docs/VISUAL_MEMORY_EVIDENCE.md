# Visual memory: the mug film and its record

![One frame of the film: the mug is shown to the chip and misclassified, then 25 stored connections are replaced](media/visual-memory-mug-still.jpg)

The film is a schematic replay of five selected events from a recorded run of 520 events. The host supplied every teaching label. The chip's on-chip learner changed the stored connections. The exploded chip drawing, colours and camera motion are illustrative. The archive has no measured electrical spike trajectories and no time ordering for individual connection replacements.

## Limits first

- The run had one seed and one cohort of ten hand-held objects.
- Before the later updates, same-session recall scored **80 of 120 (66.7%)**, which **missed the 70% bar set in advance**.
- The five events were selected for the film. The full panels, below, show how often the behaviour occurred.
- For the mug itself, later-session views were recognized **3 of 6 before** the labelled updates and **1 of 6 after** them. The film shows a same-session view.

## The five events in the film

| Event | What the host did | What the chip did |
|---|---|---|
| Plug adapter, record event 0 | Showed the first view with its teaching label | Predicted a different class, then replaced 28 stored connections |
| Mug, record event 64 | Showed the first mug view and supplied the label "mug" | Predicted "plug adapter", then replaced **25** stored connections |
| Mug from another view in the same session, record event 178 | Queried with learning off | Returned "mug". The query changed **0** connections |
| Outdoor ball from a later session, record event 308 | Supplied a labelled update | Was already correct on the ball. 26 connections replaced in the labelled update |
| Plug adapter, record event 402 | Queried with learning off | Returned "plug adapter" after the later-session update. 0 connections changed |

## Full panels (adaptive arm, 520 events)

| Panel | What it tests | Correct | Share |
|---|---|---:|---:|
| Old views, before later updates | Same-session views not used for teaching | 80 / 120 | 66.7% (missed the 70% bar) |
| Later-session views, before updates | Another session, no labelled update yet | 27 / 60 | 45.0% |
| Later-session views, after updates | Same views after 80 labelled later-session updates | 44 / 60 | 73.3% |
| Old views, after updates (retention) | Whether the earlier views were kept | 80 / 120 | 66.7% |

Every query event changed 0 connections. Of the 160 teaching events, 158 changed connections and 2 changed none.

## Check it yourself, without a chip

```sh
python3 evidence/visual-memory-20261026/counts.py
```

This recounts every number above from `instruments/explorer/generated/20261026-visual-memory-v4.json`, whose SHA-256 is `e5fafbb6ec497317fa25f02a6072ff4779ba15febb50982f24a6305754c9f713`. To scrub the events in the Explorer:

```sh
python -m pip install -r requirements-replay.txt
python -m instruments.explorer.server --bind 127.0.0.1 --port 8892 \
  --replay instruments/explorer/generated/20261026-visual-memory-v4.json
```

Open http://127.0.0.1:8892/ and select a record to see its connection changes before and after each event.

## Credit

The object frames are selected, resized frames from [CORe50](https://vlomonaco.github.io/core50/) by Vincenzo Lomonaco and Davide Maltoni, used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [third-party notices](../THIRD_PARTY_NOTICES.md).
