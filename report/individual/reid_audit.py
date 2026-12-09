"""Read-only tuning audit: observe gallery reuse without changing tracker decisions.
Run from repo root: .venv/Scripts/python.exe -X utf8 report/individual/reid_audit.py
Ground truth is read only for post-hoc labels, never for choosing a returned track ID.
"""
from pathlib import Path
import csv
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/robot")]
from day23_common.assign import linear_sum_assignment
from day23_common.metrics import iou_matrix
from robot_lab import solution as S
from robot_lab.tracker import Config, Tracker
from robot_lab.world import make_scene


def main():
    result = json.loads((ROOT / "src/robot/results.json").read_text(encoding="utf-8"))
    final = result["D"]["final"]
    cfg = Config(**{**final["base_config"], **final["overrides"]})
    original = S.reid_lookup
    records = []
    for seed in result["seeds"]["tuning"]:
        scene = make_scene(seed, "normal")
        tracker = Tracker(cfg)
        last_person = {}
        twins = {person for pair in scene.twins for person in pair}

        def observe(gallery, det_emb, max_dist=0.15):
            reused = original(gallery, det_emb, max_dist)
            if reused is not None:
                # _new receives the unchanged embedding of its current detection.
                j = int(np.argmin(np.linalg.norm(frame["emb"] - det_emb, axis=1)))
                source = int(scene.det_src[k][j])
                prior = last_person.get(reused)
                records.append({"seed": seed, "t_s": round(k * 0.1, 1),
                                "reused_id": int(reused), "previous_gt": prior,
                                "detection_gt": source,
                                "same_person": prior == source if prior is not None and source >= 0 else "unknown",
                                "lookalike_context": source in twins or prior in twins})
            return reused

        S.reid_lookup = observe
        try:
            for k, frame in enumerate(scene.frames):
                yaw = float(scene.odom[k - 1, 1]) if k else 0.0
                out = tracker.step(frame, yaw)
                boxes = np.array([box for _, box in out]).reshape(-1, 4)
                sim = iou_matrix(scene.gt_boxes[k], boxes)
                if sim.size:
                    rows, cols = linear_sum_assignment(-np.where(sim >= 0.5, sim, 0.0))
                    for i, j in zip(rows, cols):
                        if sim[i, j] >= 0.5:
                            last_person[out[j][0]] = int(scene.gt_ids[k][i])
        finally:
            S.reid_lookup = original
    path = ROOT / "report/individual/data/reid_audit_tuning.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["seed", "t_s", "reused_id", "previous_gt", "detection_gt", "same_person", "lookalike_context"])
        writer.writeheader()
        writer.writerows(records)
    wrong = [row for row in records if row["same_person"] is False]
    lookalike_wrong = [row for row in wrong if row["lookalike_context"]]
    print(f"Reuses: {len(records)}; differing last-observed GT: {len(wrong)}; lookalike context: {len(lookalike_wrong)}")
    for row in lookalike_wrong[:5]:
        print(row)
    print(path)


if __name__ == "__main__":
    main()
