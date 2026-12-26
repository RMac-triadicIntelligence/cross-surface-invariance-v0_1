# Cross-surface invariance battery v0.1

Self-contained sealed-ish pack for the claim:

> Same operations, same partial order, same dependencies, on surfaces that share nothing.

## Run

```bash
python3 cross_surface_invariance_battery_v0_1.py
```

Expected: `battery PASS` (I1–I4 + N1). A captured transcript is in `battery_PASS_transcript.txt`.

## Honest limits (from the instrument)

- Detectors read only an event stream of roles — never weights, tapes, or coordinates.
- A pass means two disjoint toy surfaces instantiate one dependency structure.
- It does **not** establish meaning restoration or generalization past two toys.
- **Author confound:** both surfaces were written by the same author to the same role vocabulary.

## Variants

`variants/` holds a near-duplicate with thinner ablation wiring (different SHA). Prefer the root script.

## Not included (not found — not invented)

- `cross_surface_battery.py` — required by `blocked/blind_third_surface_protocol.py`
- Separatrix / grace / epiphany v0.3 **runner** (results exist elsewhere; source not found)

## License

Business Source License 1.1. Licensor: Soulshine. Non-production use is free; production use requires a commercial license from the Licensor. On 2030-12-25 the work converts to the Apache License, Version 2.0. Copies published before 2026-12-25 remain available under Apache-2.0 as published. See `LICENSE` / `NOTICE`.

Sibling shelves: [raised-not-rented](https://github.com/RMac-triadicIntelligence/raised-not-rented), [organism-whole-environment-batteries](https://github.com/RMac-triadicIntelligence/organism-whole-environment-batteries), [gospel-positional-reception](https://github.com/RMac-triadicIntelligence/gospel-positional-reception).
