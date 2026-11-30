# Spatial composition: the chip learned both parts, the relation was not acquired

![Three panels side by side: the two learned part filters, the supplied directional filter on the six held-out translations, and the connection left after each relation-teaching attempt](spatial-composition.png)

Phone-friendly stacked version: [spatial-composition-portrait.png](spatial-composition-portrait.png).

**The chip learned both parts. Teaching their spatial relationship remains open.**

This is a synthetic engineering study on 16 x 16 binary scenes. It is a separate experiment from the visual-memory film on the front page.

## What the host did and what the chip did

| Step | Host | Chip |
|---|---|---|
| Part A and part B lessons | Supplied two lesson patches and the teaching label for each | Learned a nine-tap filter for each part. Both filters read back exactly as modelled, in both runs |
| Directional filter (A with B one pixel to its right) | Installed two taps by hand with learning off | Scored the 44 witness queries: 7 of 7 positives, 0 of 37 negatives |
| Relation lesson, attempt 1 (seed: A) | Supplied the joint A and B scene with relation learning on | Kept the seed tap A. The B tap was not added. Intended: A and B. Left: A only |
| Relation lesson, attempt 2 (seed: B, mirror anchor) | Same joint scene, seed moved to B | Removed the B seed and kept one A tap. The B tap was not retained. Left: one tap |

The directional filter is **supplied weights**. Its results show that the route delivers the A-then-B conjunction to the chip at inference time. They do not show that the chip learned direction.

## Counts

| Quantity | Value | Where |
|---|---|---|
| Attempt 1 jobs returned / planned | 439 / 525, 439 of 439 payloads matched | `SCORE.json`, recount |
| Attempt 1 jobs never issued | 86 | `SCORE.json`, recount |
| Attempt 2 jobs returned / planned | 91 / 177, 91 of 91 payloads matched | `SCORE.json`, recount |
| Attempt 2 jobs never issued | 86 (43 learned-state queries, 43 restored-state queries) | `SCORE.json`, recount |
| Directional-filter witness | 7 of 7 positives (the lesson scene plus six held-out translations), 0 of 37 negatives | `SCORE.json` of attempt 2 |
| The 37 negatives | 6 reversed, 6 gap-2, 6 gap-3, 6 vertical, 6 A-only, 6 B-only, 1 blank | `figure_data.json` |
| Part-lesson inserts | 8 on each part, 0 removals, in both runs | recount |

## The 37 quiet negatives are not the missing post-lesson queries

- The **37 negatives** were issued and quiet, but they were scored against the **supplied** filter. They test the filter the host installed.
- The **43 post-lesson queries** (six held-out positives, 37 negatives) would have tested the filter the chip learned from the lesson. They were **never issued**, because the run stopped when the lesson did not capture B. The final seed restore was also not observed.
- No claim is made about how a chip-learned relation would score on those queries.

## What the evidence does not establish

- It does not show the chip learned direction. Both attempts ended with a single tap.
- It does not locate why B was missing. The graph returns no intermediate tap at the relation input. Delivery during the learning pulse, capture, and read-back all remain possible failure points. An independent recount found that the part weights predict a B spike at the relation input, but that is an inference.
- One attempt each, on one chip, on one synthetic scene family. Attempt 2 used a different session and seed from attempt 1.

## Independent recount

An independent raw-file recount (not the producer's scorer) reproduced: all 599 raw files of attempt 1 and all 272 raw files of attempt 2 rehash against their manifests; all returned payloads equal the scheduled expectations; the two part filters read back as expected in both runs; learning latches were enabled only where intended; fixed relay and head weights were unchanged across the lessons; and the relation-pulse deltas above. See `RECOUNT.md`.

## Files and hashes

`MANIFEST.sha256` lists the SHA-256 of every file in this folder and of the source receipts these numbers come from. The source receipts are held in the lab record and are not part of this repository yet. The hashes let a later release be checked against what is stated here.

Regenerate the figure: `python3 make_figure.py` (needs matplotlib).

Native packet formats, learning-rule details, register layouts and capture words are not published.
