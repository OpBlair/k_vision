import base64
import cv2
import numpy as np
from ultralytics import YOLO


def iou(a, b):
    ix1 = max(a["x1"], b["x1"])
    iy1 = max(a["y1"], b["y1"])
    ix2 = min(a["x2"], b["x2"])
    iy2 = min(a["y2"], b["y2"])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]))
    area_b = max(1e-6, (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]))
    return inter / (area_a + area_b - inter)


class BytePersonTracker:
    def __init__(self, high_thresh=0.5, match_thresh=0.25, max_lost_frames=20):
        self.high_thresh = high_thresh
        self.match_thresh = match_thresh
        self.max_lost_frames = max_lost_frames
        self.next_id = 1
        self.tracks = []

    def _greedy_match(self, tracks, detections, thresh):
        pairs = []
        for t_idx, tr in enumerate(tracks):
            for d_idx, det in enumerate(detections):
                score = iou(tr["box"], det["box"])
                if score >= thresh:
                    pairs.append((score, t_idx, d_idx))
        pairs.sort(key=lambda item: item[0], reverse=True)

        matched_t = set()
        matched_d = set()
        matches = []
        for score, t_idx, d_idx in pairs:
            if t_idx not in matched_t and d_idx not in matched_d:
                matched_t.add(t_idx)
                matched_d.add(d_idx)
                matches.append((t_idx, d_idx))
        return matches, matched_t, matched_d

    def update(self, detections):
        high_dets = [d for d in detections if d["score"] >= self.high_thresh]
        low_dets = [d for d in detections if d["score"] < self.high_thresh]

        m1, matched_t1, matched_d1 = self._greedy_match(self.tracks, high_dets, self.match_thresh)
        for t_idx, d_idx in m1:
            self.tracks[t_idx]["box"] = high_dets[d_idx]["box"]
            self.tracks[t_idx]["score"] = high_dets[d_idx]["score"]
            self.tracks[t_idx]["lost"] = 0

        rem_indices = [i for i in range(len(self.tracks)) if i not in matched_t1]
        rem_tracks = [self.tracks[i] for i in rem_indices]
        m2, _, _ = self._greedy_match(rem_tracks, low_dets, self.match_thresh)
        matched_t2_real = set()
        for rel_t, d_idx in m2:
            real_t = rem_indices[rel_t]
            self.tracks[real_t]["box"] = low_dets[d_idx]["box"]
            self.tracks[real_t]["score"] = low_dets[d_idx]["score"]
            self.tracks[real_t]["lost"] = 0
            matched_t2_real.add(real_t)

        matched_all = matched_t1 | matched_t2_real
        kept = []
        for idx, tr in enumerate(self.tracks):
            if idx in matched_all:
                kept.append(tr)
            else:
                tr["lost"] += 1
                if tr["lost"] <= self.max_lost_frames:
                    kept.append(tr)
        self.tracks = kept

        for d_idx, det in enumerate(high_dets):
            if d_idx not in matched_d1:
                self.tracks.append({
                    "id": self.next_id,
                    "box": det["box"],
                    "score": det["score"],
                    "lost": 0,
                })
                self.next_id += 1

        return [
            {
                "id": tr["id"],
                "box": tr["box"],
                "score": round(float(tr["score"]), 3),
            }
            for tr in self.tracks
            if tr["lost"] == 0
        ]


class PythonVideoAnalyzer:
    def __init__(self, model_path="yolov8n.pt", conf=0.35):
        self.model = YOLO(model_path)
        self.conf = conf
        self.tracker = BytePersonTracker()
        self.prev_gray = None

    def analyze_base64_jpeg(self, b64_data: str) -> dict:
        raw = base64.b64decode(b64_data)
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return {"error": "Invalid frame"}

        vh, vw = frame.shape[:2]

        small_gray = cv2.cvtColor(
            cv2.resize(frame, (160, max(1, int(vh * 160 / max(1, vw))))),
            cv2.COLOR_BGR2GRAY,
        )
        brightness = float(np.mean(small_gray))
        if self.prev_gray is not None and self.prev_gray.shape == small_gray.shape:
            motion = float(np.mean(np.abs(small_gray.astype(np.int16) - self.prev_gray.astype(np.int16))))
        else:
            motion = 0.0
        self.prev_gray = small_gray

        results = self.model.predict(frame, classes=[0], conf=self.conf, verbose=False)
        detections = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxyn = boxes.xyxyn.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), score in zip(xyxyn, confs):
                detections.append({
                    "box": {
                        "x1": float(np.clip(x1, 0.0, 1.0)),
                        "y1": float(np.clip(y1, 0.0, 1.0)),
                        "x2": float(np.clip(x2, 0.0, 1.0)),
                        "y2": float(np.clip(y2, 0.0, 1.0)),
                    },
                    "score": float(score),
                })

        active_tracks = self.tracker.update(detections)

        return {
            "type": "analysis",
            "peopleCount": len(active_tracks),
            "resolution": f"{vw}×{vh}",
            "brightness": f"{brightness:.1f}",
            "motion": f"{motion:.1f}",
            "tracks": active_tracks,
        }