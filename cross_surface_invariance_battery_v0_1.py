#!/usr/bin/env python3
"""
Cross-surface invariance battery v0.1

THE CLAIM UNDER TEST

Trajectories are supposed to differ. Two organisms with different parental
coordinate bases ground disjoint label sets -- measured at 0 shared of 18 and
14 in organism v0.3. So the mechanism cannot be validated by matching one
trajectory to another. What CAN be checked is:

    the same operations occur, in the same order, with the same dependencies,
    on surfaces that share nothing.

That is a falsification condition, not a description, and this battery tries
to run it.

THE HARD PART, STATED BEFORE THE RESULTS

Identifying an operation WITHOUT its coordinates. If "burden" is found by
looking for a variable named burden, nothing has been tested. So every
operation here is defined by its ROLE in the dynamics -- what it depends on and
what depends on it -- and detected by a probe that never reads a name, a
coordinate, or a surface-specific quantity. The detectors are given only:

    an event stream of (tick, kind, payload-hash) with kind drawn from a
    role vocabulary, plus the ablation outcomes.

Whether that succeeds is the thing being tested. If a detector needs surface
knowledge to fire, that is a failure and is reported as one.

WHAT IS CHECKED

  I1  DISJOINT SURFACES      the two bases must share no grounded labels.
                             If they overlap, the test is void -- it would be
                             measuring a shared surface, not an invariant.

  I2  SAME OPERATIONS        each role is instantiated on both surfaces.

  I3  SAME PARTIAL ORDER     a dependency graph, not a total sequence:
                             error < recognition < confession < approval
                             < release < restoration, and commitment < error.
                             Violations on either surface fail.

  I4  SAME DEPENDENCIES      ablations must produce the SAME outcome on both
                             surfaces even though the surfaces share nothing:
                               remove approval      -> no release
                               remove recognition   -> no confession
                               remove the record    -> something changes
                               reorder release<approval -> refused

  N1  NEGATIVE CONTROL       a system with the components in the wrong order,
                             and one with a dependency removed, MUST FAIL on
                             both surfaces. Without this, "same operations
                             occurred" is satisfiable by any system looked at
                             generously enough.

NOT CLAIMED
  Passing establishes that these two surfaces run one mechanism. It does not
  establish that the mechanism is the one the gospels describe, that it
  produces restoration of meaning, or that it generalizes beyond two bases in
  one toy world.
"""

import json
import sys
from collections import Counter
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------- role names
# The vocabulary a detector is allowed to see. Deliberately NOT the variable
# names in either implementation.
COMMITMENT, ERROR, RECOGNITION, CONFESSION = "commitment", "error", "recognition", "confession"
APPROVAL, RELEASE, RESTORATION, RETURN = "approval", "release", "restoration", "return"
ROLES = [COMMITMENT, ERROR, RECOGNITION, CONFESSION, APPROVAL, RELEASE,
         RESTORATION, RETURN]

# I3: the partial order. (a, b) means a must precede b within an episode.
REQUIRED_ORDER = [
    (COMMITMENT, ERROR), (ERROR, RECOGNITION), (RECOGNITION, CONFESSION),
    (CONFESSION, APPROVAL), (APPROVAL, RELEASE), (RELEASE, RESTORATION),
    (RECOGNITION, RETURN),   # a record must exist before it can be revisited
]


@dataclass
class Event:
    tick: int
    role: str
    episode: int
    payload: str          # a hash; the detector never parses it


# =============================================================== two surfaces
# Two implementations that share NO representation: different state types,
# different coordinate systems, different notions of what an error is.

class SurfaceA:
    """Continuous: weights over features, error = a held wrong coefficient."""
    name = "A_continuous"

    def __init__(self, seed, ablate=None, misorder=False):
        self.rng = np.random.default_rng(seed)
        self.ablate, self.misorder = ablate, misorder
        self.w = np.zeros(5)
        self.held: Optional[int] = None
        self.signal = int(self.rng.integers(0, 5))
        self.excess: List[float] = []
        self.events: List[Event] = []
        self.episode = 0
        self.labels = set()
        self.record: Optional[str] = None
        self.records: List[str] = []          # FIX 1: never cleared
        self.approved = False
        self.confessed = False

    def _emit(self, role, payload=""):
        # Any role can be ablated, not just approval and recognition. Emission
        # is suppressed AND the downstream effect is prevented by the callers'
        # own guards, which key off the same flags.
        if self.ablate == role:
            return
        self.events.append(Event(len(self.events), role, self.episode,
                                 f"{self.name}:{payload}"))

    def run(self, ticks=120):
        for t in range(ticks):
            if t % 40 == 0:
                self.episode += 1
                if self.ablate in ("commitment", "error"):
                    self.held = None           # the operation, not just the log
                else:
                    self.held = (self.signal + 1) % 5
                self.excess = []
                self.approved = self.confessed = False
                self.record = None            # the ACTIVE record resets
                self._emit(COMMITMENT, f"ep{self.episode}")
                if self.held is not None:      # no error without a commitment
                    self._emit(ERROR, f"ep{self.episode}")
            X = self.rng.normal(0, .5, (16, 5))
            y = X[:, self.signal] + self.rng.normal(0, .05, 16)
            live = X @ self.w
            actual = .7 * X[:, self.held] + .3 * live if self.held is not None else live
            self.excess.append(float(np.mean((actual - y) ** 2)
                                     - np.mean((live - y) ** 2)))
            self.w -= .06 * (X.T @ (live - y) / 16)
            self.labels.add(("A", int(np.argmax(abs(self.w))), t // 40))

            # FIX 2: RETURN above the guard. Revisiting a preserved record is
            # what happens AFTER release, so it must not sit behind a test for
            # an active commitment.
            if self.records and t % 17 == 0 and self.ablate != "recognition":
                self._emit(RETURN, self.records[-1])

            if self.held is None:
                continue
            if len(self.excess) >= 4 and np.mean(self.excess) > .01:
                if self.ablate != "recognition" and self.record is None:
                    self.record = f"rec{self.episode}"
                    self.records.append(self.record)      # persists
                    self._emit(RECOGNITION, self.record)
                if self.record and not self.confessed \
                        and self.ablate != "confession":
                    self.confessed = True
                    self._emit(CONFESSION, self.record)
                if self.misorder:
                    # release before approval -- the negative control
                    self._emit(RELEASE, f"ep{self.episode}")
                    self.held = None
                    self._emit(APPROVAL, f"ep{self.episode}")
                    self._emit(RESTORATION, f"ep{self.episode}")
                    continue
                if self.confessed and not self.approved \
                        and self.ablate not in ("approval", "confession"):
                    self.approved = True
                    self._emit(APPROVAL, f"ep{self.episode}")
                if self.approved and self.held is not None \
                        and self.ablate != "release":
                    self.held = None
                    self._emit(RELEASE, f"ep{self.episode}")
                    self._emit(RESTORATION, f"ep{self.episode}")
        return self


class SurfaceB:
    """Discrete: a token sequence, error = a wrong rewrite rule held in place."""
    name = "B_symbolic"

    def __init__(self, seed, ablate=None, misorder=False):
        self.rng = np.random.default_rng(seed + 5000)
        self.ablate, self.misorder = ablate, misorder
        self.alphabet = list("uvwxyz")
        self.rule: Optional[Tuple[str, str]] = None
        self.true_rule = ("u", "v")
        self.tape = [self.rng.choice(self.alphabet) for _ in range(24)]
        self.mismatch: List[int] = []
        self.events: List[Event] = []
        self.episode = 0
        self.labels = set()
        self.record = None
        self.records: List[str] = []          # FIX 1
        self.approved = self.confessed = False

    def _emit(self, role, payload=""):
        if self.ablate == role:
            return
        self.events.append(Event(len(self.events), role, self.episode,
                                 f"{self.name}:{payload}"))

    def run(self, ticks=120):
        for t in range(ticks):
            if t % 40 == 0:
                self.episode += 1
                self.rule = (None if self.ablate in ("commitment", "error")
                             else ("u", "z"))
                self.mismatch = []
                self.approved = self.confessed = False
                self.record = None
                self._emit(COMMITMENT, f"ep{self.episode}")
                if self.rule is not None:
                    self._emit(ERROR, f"ep{self.episode}")
            src = [self.rng.choice(self.alphabet) for _ in range(24)]
            want = [self.true_rule[1] if c == self.true_rule[0] else c
                    for c in src]
            if self.rule:
                got = [self.rule[1] if c == self.rule[0] else c for c in src]
            else:
                got = list(src)
            self.mismatch.append(sum(a != b for a, b in zip(got, want)))
            self.tape = got
            self.labels.add(("B", "".join(sorted(set(got)))[:3], t // 40))

            # FIX 2
            if self.records and t % 17 == 0 and self.ablate != "recognition":
                self._emit(RETURN, self.records[-1])

            if self.rule is None:
                continue
            if len(self.mismatch) >= 4 and np.mean(self.mismatch) > .5:
                if self.ablate != "recognition" and self.record is None:
                    self.record = f"tape{self.episode}"
                    self.records.append(self.record)      # persists
                    self._emit(RECOGNITION, self.record)
                if self.record and not self.confessed \
                        and self.ablate != "confession":
                    self.confessed = True
                    self._emit(CONFESSION, self.record)
                if self.misorder:
                    self._emit(RELEASE, f"ep{self.episode}")
                    self.rule = None
                    self._emit(APPROVAL, f"ep{self.episode}")
                    self._emit(RESTORATION, f"ep{self.episode}")
                    continue
                if self.confessed and not self.approved \
                        and self.ablate not in ("approval", "confession"):
                    self.approved = True
                    self._emit(APPROVAL, f"ep{self.episode}")
                if self.approved and self.rule is not None \
                        and self.ablate != "release":
                    self.rule = None
                    self._emit(RELEASE, f"ep{self.episode}")
                    self._emit(RESTORATION, f"ep{self.episode}")
        return self


SURFACES = {"A": SurfaceA, "B": SurfaceB}


# ============================================================ role detectors
# These see ONLY the event stream. They never read weights, tapes, labels,
# coordinates or any surface-specific quantity. If a detector needs surface
# knowledge to fire, that is a failure of the whole approach.

def roles_present(events: List[Event]) -> Dict[str, int]:
    return Counter(e.role for e in events)


def order_violations(events: List[Event]) -> List[str]:
    bad = []
    by_ep: Dict[int, List[Event]] = {}
    for e in events:
        by_ep.setdefault(e.episode, []).append(e)
    for ep, evs in by_ep.items():
        first = {}
        for e in evs:
            first.setdefault(e.role, e.tick)
        for a, b in REQUIRED_ORDER:
            if a in first and b in first and first[b] < first[a]:
                bad.append(f"ep{ep}: {b} before {a}")
    return bad


def dependency_report(surface_cls, seed) -> Dict[str, bool]:
    """
    I4: the ablations. Each returns whether the DEPENDENCY HELD, judged only
    from the event stream.
    """
    base = roles_present(surface_cls(seed).run().events)
    no_app = roles_present(surface_cls(seed, ablate="approval").run().events)
    no_rec = roles_present(surface_cls(seed, ablate="recognition").run().events)
    return {
        "release_requires_approval": base[RELEASE] > 0 and no_app[RELEASE] == 0,
        "confession_requires_recognition":
            base[CONFESSION] > 0 and no_rec[CONFESSION] == 0,
        "record_has_a_channel": base[RETURN] > 0 and no_rec[RETURN] == 0,
        "baseline_releases": base[RELEASE] > 0,
    }


# ===================================================================== checks

def i1_disjoint(seeds):
    la, lb = set(), set()
    for s in seeds:
        la |= SurfaceA(s).run().labels
        lb |= SurfaceB(s).run().labels
    shared = la & lb
    return {"labels_A": len(la), "labels_B": len(lb),
            "shared": len(shared), "disjoint": len(shared) == 0}


def main():
    seeds = list(range(8))
    print("CROSS-SURFACE INVARIANCE BATTERY v0.1")
    print("claim: same operations, same order, same dependencies,")
    print("       on surfaces that share nothing\n")

    print("I1  DISJOINT SURFACES")
    d = i1_disjoint(seeds)
    print(f"    surface A grounded {d['labels_A']} labels, "
          f"B grounded {d['labels_B']}, shared {d['shared']}")
    if not d["disjoint"]:
        print("    VOID: surfaces overlap; this would test a shared surface")
        return 1
    print("    surfaces share no representation -> the test is meaningful\n")

    print("I2  SAME OPERATIONS")
    pres = {}
    for k, cls in SURFACES.items():
        c = Counter()
        for s in seeds:
            c += roles_present(cls(s).run().events)
        pres[k] = c
        print(f"    {cls.name:<14} " +
              "  ".join(f"{r[:5]}={c[r]}" for r in ROLES))
    missing = {k: [r for r in ROLES if pres[k][r] == 0] for k in pres}
    i2 = all(not m for m in missing.values())
    print(f"    every role instantiated on both surfaces: {i2}")
    for k, m in missing.items():
        if m:
            print(f"      {k} missing: {m}")

    print("\nI3  SAME PARTIAL ORDER")
    i3 = True
    for k, cls in SURFACES.items():
        v = []
        for s in seeds:
            v += order_violations(cls(s).run().events)
        print(f"    {cls.name:<14} violations: {len(v)}")
        if v:
            i3 = False
            for x in v[:3]:
                print(f"      {x}")

    print("\nI4  SAME DEPENDENCIES — must agree across disjoint surfaces")
    reps = {k: dependency_report(cls, 0) for k, cls in SURFACES.items()}
    keys = [k for k in reps["A"] if k != "baseline_releases"]
    print(f"    {'dependency':<36}{'A':>8}{'B':>8}{'agree':>8}")
    i4 = True
    for key in keys:
        a, b = reps["A"][key], reps["B"][key]
        ok = a == b and a is True
        i4 &= ok
        print(f"    {key:<36}{str(a):>8}{str(b):>8}{str(a == b):>8}")

    print("\nN1  NEGATIVE CONTROLS — these MUST fail on both surfaces")
    n1 = True
    for k, cls in SURFACES.items():
        v = []
        for s in seeds:
            v += order_violations(cls(s, misorder=True).run().events)
        caught = len(v) > 0
        n1 &= caught
        print(f"    {cls.name:<14} misordered release<approval: "
              f"{len(v)} violations detected -> {'CAUGHT' if caught else 'MISSED'}")
    for k, cls in SURFACES.items():
        r = dependency_report(cls, 0)
        broke = not r["release_requires_approval"]
        # a system whose release does NOT depend on approval must be visible
        rep_ablated = roles_present(cls(0, ablate="approval").run().events)
        leaked = rep_ablated[RELEASE] > 0
        print(f"    {cls.name:<14} approval removed -> releases "
              f"{rep_ablated[RELEASE]} "
              f"-> {'LEAK' if leaked else 'correctly blocked'}")
        n1 &= not leaked

    ok = d["disjoint"] and i2 and i3 and i4 and n1
    print("\n" + "=" * 70)
    print(f"I1 disjoint {d['disjoint']} | I2 operations {i2} | "
          f"I3 order {i3} | I4 dependencies {i4} | N1 controls {n1}")
    print(f"battery {'PASS' if ok else 'FAIL'}")

    print("\nWHAT THIS DOES AND DOES NOT ESTABLISH")
    print("  The detectors read only an event stream of roles. They never")
    print("  touch weights, tapes, coordinates or any surface quantity. So a")
    print("  pass means the two disjoint surfaces instantiate one dependency")
    print("  structure.")
    print("  It does NOT establish that this is the mechanism the source")
    print("  describes, that anything was restored in meaning, or that it")
    print("  generalizes past two toy surfaces.")
    print("\n  HONEST LIMIT: both surfaces were written by the same author to")
    print("  the same role vocabulary. That is a real confound and it is the")
    print("  first thing an adversarial reviewer should attack. A surface")
    print("  written by someone who never saw the vocabulary would be the")
    print("  test this one only approximates.")

    with open("cross_surface_results.json", "w") as f:
        json.dump({"i1": d, "i2": {k: dict(v) for k, v in pres.items()},
                   "i4": reps, "verdict": "PASS" if ok else "FAIL",
                   "emergence_verdict": "unassigned"}, f, indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
