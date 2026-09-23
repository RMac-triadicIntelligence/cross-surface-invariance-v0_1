# Blocked — not runnable as shipped

`blind_third_surface_protocol.py` imports `cross_surface_battery as CSB` and expects
`ROLES`, `REQUIRED_ORDER`, `APPROVAL`, `RECOGNITION`, `SurfaceA`, `SurfaceB`.

No file named `cross_surface_battery.py` was found in the Sep 2026 uploads or later
find-sets. The self-contained invariance battery in the repo root embeds similar
surfaces but is **not** that module, and inventing a shim would invent evidence
interface. Left here for archaeology only.
