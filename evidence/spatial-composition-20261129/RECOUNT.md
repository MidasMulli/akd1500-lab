# Independent recount summary

Source: an independent raw-file recount of attempt 1 (own code, no hardware), plus a second independent recount of attempt 2. Native packet layouts, register fields and capture words are omitted here.

## Attempt 1 (seed: A)

| Check | Result |
|---|---|
| Raw files rehashed against manifest | 599 of 599 |
| Jobs returned | 439, consecutive, 86 never issued |
| Returned payloads equal to scheduled expectation | 439 of 439 |
| Expected positives among never-issued jobs | all six held-out positives |
| Part lessons | Both parts learned, 8 inserts and 0 removals each. Matched sham lessons changed nothing |
| Relation learner during part lessons | Untouched |
| Relation lesson with parts off | No change, as expected |
| Relation sham | No change |
| Relation lesson with parts on | The A seed tap was unchanged and no B tap was added. The allocator spent nothing. Intended: A and B |
| Fixed relay and head weights | Equal to the compiled weights in all 140 snapshots |
| Learning latches | Enabled only where intended in all 9 pulses |

Inference by the recount, labelled as such: the learned part weights predict that B is present at the relation input, so B was probably delivered and not captured. B absent at the input cannot be excluded. This graph has no intermediate tap to settle it.

## Attempt 2 (seed: B, mirror anchor)

| Check | Result |
|---|---|
| Raw files rehashed against manifest | 272 of 272 |
| Jobs returned | 91 of 177, 86 never issued (43 learned-state queries, 43 restored-state queries) |
| Returned payloads equal to scheduled expectation | 91 of 91, no discrepancy |
| Directional-filter witness | Positive calls on the 7 expected positives, none on the 37 negatives |
| Witness removal | Original relation state restored byte for byte |
| Mirror sham and its 43 queries | Quiet, state unchanged |
| Relation lesson | The B seed was removed, one A tap was added, B was not retained. The allocator spent nothing. Intended: A and B |
| Protected part weights | Unchanged |
| Fixed relay and head weights | Unchanged |
| Card release | Clean in 0.506 s, no new kernel messages |
