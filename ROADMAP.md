# Roadmap (updated December 18, 2026)

Our closed October through December hardware runs established autonomous on-chip plasticity primitives on synthetic streams, closed-loop PX4 simulated-flight drift and per-room learning wins (+0.267 to +0.385), live camera object learning (303 of 360 vs 233), and steady-timing execution beside a 3B to 4B vision/language model on a Jetson Orin Nano. The next milestones bridge those separate arcs onto real physical hardware:

1. **Physical X500 V2 indoor sentry bring-up:** Validate sim-to-real pilots matched to the real Holybro X500 V2 footprint, OAK-D Pro field of view and stereo depth noise, then complete bench smoke-testing, Pixhawk 6C hardware-in-the-loop checks, and tethered indoor flight with the Jetson Orin Nano Super + M.2 AKD1500.
2. **Shared on-chip perception feeding multiple isolated memories:** Move beyond host-routed room/drone learning frames so one resident on-chip visual encoder feeds selectable learning memories directly.
3. **Autonomous gating, protection and retirement in real embodied loops:** Bring the autonomous October to December mechanisms (chip-decided teaching triggers, admission control, consensus protection, and contradiction retirement without bank reset) from synthetic streams and Pong into multi-room flight and camera memory.
4. **Similarity-based open-set memory:** Qualify useful similarity readout and bounded-budget replacement on genuinely novel scenes (where the October 28 exact-recall new-scene screen failed).

No experiment is launched by this roadmap. Earlier campaigns remain closed. [Current status](docs/STATUS.md), [research index](docs/RESEARCH_INDEX.md), [two-month synthesis](https://midasmulli.github.io/lab-notebook/entries/2026-12-18-akd1500-what-two-months-on-silicon-showed/), [downloads](docs/REPRODUCING.md), [historical roadmap](docs/history/roadmap-through-20261025.md).
