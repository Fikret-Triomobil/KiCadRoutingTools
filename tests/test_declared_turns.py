"""The declared turns (`blocks[].rotation`, `rotation_candidates`) reach
`place_simple` (Y-5).

`docs/floorplan-intent.md` says `blocks[].rotation` is the author's decision
(that angle) and `rotation_candidates` the set a search may choose from, and
that `place_simple` does **not** read them -- until Y-5 only
`place_fanout_clearance`'s cap turns did (#1122). Y-5 wires `floorplan`'s ONE
mapping (`rotations_for_ref` + `declared_ladder`) into the placer: each
declared part starts on its ladder's first angle and the anneal turns it only
within the ladder (`Annealer.rots`), a `gturn`/`swap` carrying a part off its
ladder refused (`Annealer._turns_ok`).

Checked here on esp_prog, whose plain run leaves U1 at 270:

- `rotation_candidates: [90, 180]` on U1 ends at 90 or 180 -- the claim moves
  it, the run's own 270 is no longer reachable;
- `rotation: 270` on U1 ends at 270 exactly;
- no claim: the placer is unchanged (empty `rotations`, so `Annealer.rots` is
  empty and every pose passes), which the unit checks below pin down without
  a run.
"""

import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in ('py_placer', 'py_router', 'py_tools', 'tests'):
    sys.path.insert(0, os.path.join(ROOT, _p))

from kicad_parser import parse_kicad_pcb                      # noqa: E402
from placement import floorplan as fp                         # noqa: E402
from placement.simple_anneal import Annealer                  # noqa: E402

BOARD = os.path.join(ROOT, 'kicad_files', 'esp_prog.kicad_pcb')
GROUPS = {'schema': 1, 'groups': [
    {'name': 'power', 'refs': ['U2', 'C1', 'C3']},
    {'name': 'core', 'refs': ['U1', 'Y1', 'C2', 'C4', 'R3', 'R4']},
    {'name': 'autoreset', 'refs': ['Q1', 'Q2', 'R1', 'R2']}]}
MOVES = 4000
FAILS = []


def ok(name, cond, detail=''):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}"
          + (f"  ({detail})" if detail and not cond else ''))
    if not cond:
        FAILS.append(name)


def run(td, blocks, tag):
    """Place the board with `blocks` as the intent's, `{ref: rotation}` back."""
    pcb = parse_kicad_pcb(BOARD)
    intent = fp.emit_intent(pcb, BOARD)
    intent['blocks'] = blocks
    ipath = os.path.join(td, f'intent_{tag}.json')
    with open(ipath, 'w', encoding='utf-8') as fh:
        json.dump(intent, fh)
    gpath = os.path.join(td, 'groups.json')
    with open(gpath, 'w', encoding='utf-8') as fh:
        json.dump(GROUPS, fh)
    out = os.path.join(td, f'out_{tag}.kicad_pcb')
    cmd = [sys.executable, os.path.join(ROOT, 'py_placer', 'place_simple.py'),
           BOARD, out, '--groups', gpath, '--intent', ipath,
           '--seed', '0', '--moves', str(MOVES),
           '--json', os.path.join(td, f'rep_{tag}.json')]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if r.returncode:
        ok(f"{tag}: place_simple ran", False, f"rc={r.returncode} {r.stderr[-400:]}")
        return {}, ''
    placed = parse_kicad_pcb(out)
    rots = {ref: f.rotation % 360.0 for ref, f in placed.footprints.items()}
    return rots, r.stdout


def main():
    with tempfile.TemporaryDirectory(prefix='declared_turns_') as td:
        plain, log = run(td, [], 'plain')
        ok("plain run leaves U1 at 270 (the angle the claim has to beat)",
           plain.get('U1') == 270.0, f"U1 {plain.get('U1')}")
        ok("no claim: no 'declared turns' note", 'declared turns' not in log)

        cand, log = run(td, [{'name': 'modul', 'refs': ['U1'],
                              'rotation_candidates': [90.0, 180.0]}], 'cand')
        ok("rotation_candidates: the note names the ladder",
           'declared turns: U1 among 90/180' in log, log[-300:])
        ok("rotation_candidates: U1 ends on a declared angle",
           cand.get('U1') in (90.0, 180.0), f"U1 {cand.get('U1')}")

        one, log = run(td, [{'name': 'jak', 'refs': ['U1'], 'rotation': 270.0}], 'one')
        ok("rotation: the note names the single angle",
           'declared turns: U1 at 270' in log, log[-300:])
        ok("rotation: U1 ends at 270 exactly", one.get('U1') == 270.0,
           f"U1 {one.get('U1')}")

    # the backstop, without a model: `_turns_ok` is the only reader of `rots`
    # in `propose`, so it can be pinned on a bare Annealer
    a = Annealer.__new__(Annealer)
    a.rots = {}
    ok("no ladder: every pose passes (the placer is unchanged)",
       a._turns_ok({'U1': (0.0, 0.0, 270.0)}) is True)
    a.rots = {'U1': (90.0, 180.0)}
    ok("off-ladder turn refused", a._turns_ok({'U1': (0.0, 0.0, 270.0)}) is False)
    ok("on-ladder turn allowed", a._turns_ok({'U1': (0.0, 0.0, 180.0)}) is True)
    ok("a part with no ladder is untouched", a._turns_ok({'R1': (0.0, 0.0, 270.0)}) is True)

    print(f"\n{len(FAILS)} failure(s)" if FAILS else "\nALL PASS")
    return 1 if FAILS else 0


if __name__ == '__main__':
    raise SystemExit(main())
