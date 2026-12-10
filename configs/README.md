# Calibration files

Create **one YAML file named exactly `<sequence>.yaml` per camera/sequence**. For example,
`red-00-00-front-left.yaml`. Do not reuse a template without inspecting the relevant scene.

`L` is the safety line; `E` is the platform edge. The quadrilateral between them is `Z`.
Create one with `railguard calibrate --image <frame> --out configs/<sequence>.yaml`
(click the four endpoints L0/L1/E0/E1 in an OpenCV desktop window), or edit a normalized
YAML by hand. Camera image views must match.

These files are only used by the legacy commands (`predict`, `evaluate`, `run-experiment`). The final
single-image pipeline (`railguard demo`, `railguard g2`–`g5-swap`) detects L and E
automatically on every image and does not read them.

**Important:** The official RailEye3D `beyond_safety_line` field is a boolean supervision
label; it is *not* a coordinate from which a camera's line can be recovered.

Without calibration, prediction/evaluation fails explicitly. `--auto-boundary` permits an
unvalidated OpenCV heuristic for visual experimentation but must be reported separately
from manual calibration in experiments.
