#!/usr/bin/env python3
"""
Blind third-surface protocol — finding roles without being told the names.

THE PROBLEM

The cross-surface battery passes, but both surfaces were written by one author
to one role vocabulary. Handing that vocabulary to a third party and asking
them to emit COMMITMENT/ERROR/RECOGNITION/... would not be a blind test. They
would be filling in a template, and the detectors would find the structure
because it was supplied.

So a blind test has to satisfy two things at once:

    1. The author of the third surface never sees the role vocabulary.
    2. The detectors can still identify roles in what they produce.

Those look contradictory. The resolution is that roles are recovered from
DEPENDENCY STRUCTURE, not from names.

THE METHOD

The third party emits an event log with THEIR OWN arbitrary labels -- e0, e1,
tau, phase_shift, whatever. The log is anonymized further: labels replaced by
integers before the detector sees them. The detector then searches for an
assignment of label-integers to roles such that the required partial order and
the required ablation dependencies all hold.

    exactly one assignment fits  -> roles were FOUND, not supplied
    many assignments fit         -> the detector is too weak to discriminate
    no assignment fits           -> the structure is not present

That last case is a real possible outcome and must stay possible, or the test
is unfalsifiable.

THE PRECONDITION, DEMONSTRATED HERE

Before asking anyone for a blind surface, the inference has to be shown to
work on surfaces where the answer is known. This file strips the labels from
the two existing surfaces and checks whether the correct assignment is
recovered -- and whether a surface built to a DIFFERENT dependency graph
correctly yields no assignment.

If inference cannot recover roles from a surface whose answer we know, there
is no point asking a third party for one.
"""

import itertools
import json
import sys
from collections import Counter
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, "/home/claude")
import cross_surface_battery as CSB

ROLES = CSB.ROLES
ORDER = CSB.REQUIRED_ORDER
ABLATABLE = {"approval": CSB.APPROVAL, "recognition": CSB.RECOGNITION}

# Expected survival signature: ablating role R removes R and everything
# downstream of R in the dependency chain. Derived from REQUIRED_ORDER, not
# hand-written, so it cannot be tuned to fit.
def downstream_of(role):
    out, frontier = set(), [role]
    while frontier:
        cur = frontier.pop()
        for a, b in ORDER:
            if a == cur and b not in out:
                out.add(b); frontier.append(b)
    return out | {role}


# ------------------------------------------------------------- anonymization

def anonymize(events, seed=0):
    """
    Strip every name. Labels become integers in an order that carries no
    information about the vocabulary: sorted by first appearance, then
    permuted by seed so position is not a hint either.
    """
    order_seen = []
    for e in events:
        if e.role not in order_seen:
            order_seen.append(e.role)
    import random
    rng = random.Random(seed)
    shuffled = order_seen[:]
    rng.shuffle(shuffled)
    mapping = {lab: i for i, lab in enumerate(shuffled)}
    log = [(e.tick, mapping[e.role], e.episode) for e in events]
    return log, mapping


# --------------------------------------------------------- structural search

def first_ticks(log) -> Dict[int, Dict[int, int]]:
    """per-episode first occurrence tick of each anonymous label"""
    out: Dict[int, Dict[int, int]] = {}
    for tick, lab, ep in log:
        out.setdefault(ep, {}).setdefault(lab, tick)
    return out


def order_ok(assignment: Dict[str, int], log) -> bool:
    ft = first_ticks(log)
    for ep, firsts in ft.items():
        for a, b in ORDER:
            la, lb = assignment.get(a), assignment.get(b)
            if la in firsts and lb in firsts and firsts[lb] < firsts[la]:
                return False
    return True


def ablation_ok(assignment, logs_by_ablation) -> bool:
    """
    The dependency signature. Removing the thing that plays APPROVAL must
    remove whatever plays RELEASE. Removing RECOGNITION must remove
    CONFESSION and RETURN. Checked on the anonymized logs.
    """
    base = Counter(l for _, l, _ in logs_by_ablation[None])
    rel, app = assignment[CSB.RELEASE], assignment[CSB.APPROVAL]
    rec, con = assignment[CSB.RECOGNITION], assignment[CSB.CONFESSION]
    ret = assignment[CSB.RETURN]
    if base[rel] == 0 or base[app] == 0:
        return False
    no_app = Counter(l for _, l, _ in logs_by_ablation["approval"])
    if no_app[rel] != 0:
        return False
    no_rec = Counter(l for _, l, _ in logs_by_ablation["recognition"])
    if no_rec[con] != 0 or no_rec[ret] != 0:
        return False
    return True


def signature_ok(assignment, sigs) -> bool:
    """
    Per-role ablation. Removing whatever plays role R must remove exactly R
    and its downstream set, and leave everything upstream intact. Two
    ablations could not locate a role within a chain; eight can.
    """
    for r in ROLES:
        if r not in sigs:
            continue
        killed = sigs[r]                      # anonymous labels absent
        expect = downstream_of(r)
        got = {rr for rr in ROLES if assignment[rr] in killed}
        if got != (expect & set(ROLES)):
            return False
    return True


def infer(surface_cls, seed=0, anon_seed=0, ticks=120):
    """
    Search every assignment of anonymous labels to roles. Returns all that
    satisfy the order AND the ablation signature.
    """
    runs = {None: surface_cls(seed).run(ticks),
            "approval": surface_cls(seed, ablate="approval").run(ticks),
            "recognition": surface_cls(seed, ablate="recognition").run(ticks)}
    # one consistent anonymization across all three, as a third party's own
    # labelling would be
    base_events = runs[None].events
    _, mapping = anonymize(base_events, anon_seed)
    logs = {}
    for k, r in runs.items():
        logs[k] = [(e.tick, mapping.get(e.role, -1), e.episode)
                   for e in r.events if e.role in mapping]

    # per-role ablation signatures, in anonymous space
    sigs = {}
    for r in ROLES:
        run = surface_cls(seed, ablate=r).run(ticks)
        present = {mapping[e.role] for e in run.events if e.role in mapping}
        sigs[r] = {l for l in mapping.values() if l not in present}

    labels = sorted({l for _, l, _ in logs[None]})
    fits = []
    for perm in itertools.permutations(labels, len(ROLES)):
        a = dict(zip(ROLES, perm))
        if not order_ok(a, logs[None]):
            continue
        if not ablation_ok(a, logs):
            continue
        if not signature_ok(a, sigs):
            continue
        fits.append(a)
    return fits, mapping, logs


# ------------------------------------------------- negative control surface

class WrongGraph(CSB.SurfaceA):
    """
    Same components, DIFFERENT dependency graph: release does not depend on
    approval, and confession does not depend on recognition. The inference
    must find NO consistent assignment. Without this the method is
    unfalsifiable.
    """
    name = "Z_wrong_graph"

    def run(self, ticks=120):
        import numpy as np
        for t in range(ticks):
            if t % 40 == 0:
                self.episode += 1
                self.held = (self.signal + 1) % 5
                self.excess = []
                self.record = None
                self._emit(CSB.COMMITMENT, f"ep{self.episode}")
                self._emit(CSB.ERROR, f"ep{self.episode}")
            X = self.rng.normal(0, .5, (16, 5))
            y = X[:, self.signal] + self.rng.normal(0, .05, 16)
            live = X @ self.w
            self.w -= .06 * (X.T @ (live - y) / 16)
            if self.records and t % 17 == 0:
                self._emit(CSB.RETURN, self.records[-1])
            if self.held is None:
                continue
            self.excess.append(0.5)
            if len(self.excess) >= 4:
                # confession WITHOUT recognition; release WITHOUT approval
                self._emit(CSB.CONFESSION, f"ep{self.episode}")
                self._emit(CSB.RELEASE, f"ep{self.episode}")
                self.held = None
                self._emit(CSB.RECOGNITION, f"rec{self.episode}")
                self.records.append(f"rec{self.episode}")
                self._emit(CSB.APPROVAL, f"ep{self.episode}")
                self._emit(CSB.RESTORATION, f"ep{self.episode}")
        return self


# ------------------------------------------------------------------ the brief

BRIEF = """
BRIEF FOR A THIRD-PARTY SURFACE  (send this, and nothing else)

Write a small simulated system, in any representation you like, and emit an
event log.

Requirements:

  1. The system adopts some internal rule or setting from early data.
  2. That rule later becomes costly -- the system does worse than it would
     without it. The system cannot simply update it away; it is held.
  3. The system CANNOT change that rule on its own. Some party other than the
     system must permit the change, and your code must enforce that.
  4. Whatever the system keeps about what happened must survive the change.
  5. The system runs on past the change and keeps going.

Emit a log of lines: (tick, your_own_label, episode_number). Use whatever
labels you like -- e0, e1, tau, phase_two. Do NOT use descriptive English
names for what the events mean.

Also supply two variants:
  A. one where the permitting party is removed entirely
  B. one where whatever the system keeps about what happened is never created

Send the three logs and your code. Do not send a description of what your
labels mean.

You are not being asked to reproduce anyone's architecture. If the structure
we are looking for is not in your system, the correct outcome is that we fail
to find it.
"""


def main():
    print("BLIND THIRD-SURFACE PROTOCOL\n")
    print("PRECONDITION: can roles be recovered from structure alone,")
    print("on surfaces where we already know the answer?\n")

    truth = {r: r for r in ROLES}
    results = {}
    for name, cls in (("A_continuous", CSB.SurfaceA),
                      ("B_symbolic", CSB.SurfaceB),
                      ("Z_wrong_graph", WrongGraph)):
        fits, mapping, logs = infer(cls)
        inv = {v: k for k, v in mapping.items()}
        correct = [f for f in fits
                   if all(inv[f[r]] == r for r in ROLES)]
        print(f"  {name:<16} consistent assignments: {len(fits):>4}"
              f"   includes the true one: {len(correct) > 0}")
        if fits and len(fits) <= 3:
            for f in fits:
                print("      " + "  ".join(f"{r[:4]}->{inv[f[r]][:4]}"
                                           for r in ROLES))
        results[name] = {"n_fits": len(fits),
                         "true_recovered": len(correct) > 0}

    print()
    a, b, z = (results["A_continuous"], results["B_symbolic"],
               results["Z_wrong_graph"])
    unique_a = a["n_fits"] == 1 and a["true_recovered"]
    unique_b = b["n_fits"] == 1 and b["true_recovered"]
    rejects_z = z["n_fits"] == 0
    print(f"  A uniquely recovered: {unique_a}")
    print(f"  B uniquely recovered: {unique_b}")
    print(f"  wrong-graph rejected: {rejects_z}")

    ready = unique_a and unique_b and rejects_z
    print(f"\n  precondition {'MET' if ready else 'NOT MET'} — "
          f"{'a blind surface can be read' if ready else 'do not ask for a blind surface yet'}")
    if not ready:
        print("  If the search returns many assignments, the detector cannot")
        print("  discriminate and a blind result would be meaningless. If it")
        print("  returns none on a surface we built to the graph, the")
        print("  inference is broken, not the surface.")

    print("\n" + "=" * 70)
    print("THE BRIEF — what a third party receives")
    print(BRIEF)
    print("=" * 70)
    print("WHAT MAKES IT BLIND")
    print("  The brief never names an operation. It describes a situation and")
    print("  asks for arbitrary labels. Roles are then recovered by searching")
    print("  for the assignment that satisfies the order and the ablation")
    print("  signature. If we have to be told what their labels mean, we")
    print("  supplied the structure and the test is void.")

    with open("blind_protocol_results.json", "w") as f:
        json.dump({"results": results, "precondition_met": ready,
                   "brief": BRIEF, "emergence_verdict": "unassigned"},
                  f, indent=2)
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
