"""Protocol v2, G5: swapped-direction check (val = Fels, test = Stockerau) with the same rules.

    railguard g5-swap      # outputs/real_eval/g5_swap/

G1 val stage, G2 and G3 are rerun on data/processed/splits_swap.csv; the G1 train stage
(danger_zone only) is reused because it does not depend on the RailEye3D split.
"""
from __future__ import annotations

from pathlib import Path

OUT = Path("outputs/real_eval/g5_swap")
SWAP = "data/processed/splits_swap.csv"


def run(jobs: int = 12, log=print) -> dict:
    from . import g2, g3, m2_select
    m2_select.run(OUT / "m2_select", manifest=SWAP, jobs=jobs,
                  reuse_train=Path("outputs/real_eval/m2_select/train_frames.csv"), log=log)
    g2.run(OUT / "g2", manifest=SWAP, g1=OUT / "m2_select" / "selection.json", jobs=jobs, log=log)
    return g3.run(OUT / "g3", manifest=SWAP, g2=OUT / "g2" / "g2.json", jobs=jobs, prev=None, log=log)
