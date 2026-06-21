from __future__ import annotations

from dataclasses import dataclass, field

from .utils import Config


@dataclass
class _Cluster:
    sum_x: float = 0.0
    sum_y: float = 0.0
    score_sum: float = 0.0
    n: int = 0
    frames: set[int] = field(default_factory=set)
    first_frame: int = 10**12
    last_frame: int = -1

    @property
    def x(self) -> float:
        return self.sum_x / max(self.n, 1)

    @property
    def y(self) -> float:
        return self.sum_y / max(self.n, 1)

    def add(self, frame: int, detection: dict[str, float]) -> None:
        self.sum_x += detection["x"]
        self.sum_y += detection["y"]
        self.score_sum += detection["score"]
        self.n += 1
        self.frames.add(frame)
        self.first_frame = min(self.first_frame, frame)
        self.last_frame = max(self.last_frame, frame)


def _candidate_clusters(
    x: float,
    y: float,
    grid: dict[tuple[int, int], set[int]],
    radius: float,
) -> set[int]:
    cell_size = max(radius, 1.0)
    cx = int(x // cell_size)
    cy = int(y // cell_size)
    candidates: set[int] = set()
    for yy in range(cy - 1, cy + 2):
        for xx in range(cx - 1, cx + 2):
            candidates.update(grid.get((xx, yy), set()))
    return candidates


def build_lattice_sites(
    all_detections: dict[int, list[dict[str, float]]],
    config: Config,
) -> list[dict[str, object]]:
    radius = float(config.match_radius)
    radius2 = radius * radius
    clusters: list[_Cluster] = []
    grid: dict[tuple[int, int], set[int]] = {}
    cell_size = max(radius, 1.0)

    for frame in sorted(all_detections):
        for detection in sorted(
            all_detections[frame],
            key=lambda item: item.get("score", 0.0),
            reverse=True,
        ):
            x = detection["x"]
            y = detection["y"]
            best_id: int | None = None
            best_dist2 = radius2
            for cluster_id in _candidate_clusters(x, y, grid, radius):
                cluster = clusters[cluster_id]
                dist2 = (cluster.x - x) ** 2 + (cluster.y - y) ** 2
                if dist2 <= best_dist2:
                    best_id = cluster_id
                    best_dist2 = dist2

            if best_id is None:
                best_id = len(clusters)
                clusters.append(_Cluster())

            cluster = clusters[best_id]
            cluster.add(frame, detection)
            cx = int(cluster.x // cell_size)
            cy = int(cluster.y // cell_size)
            grid.setdefault((cx, cy), set()).add(best_id)

    if all_detections:
        first_frame = min(all_detections)
    else:
        first_frame = 0

    sites: list[dict[str, object]] = []
    for cluster in clusters:
        support_count = len(cluster.frames)
        if support_count < config.min_site_support:
            continue
        if cluster.first_frame > first_frame + config.stable_len and support_count >= config.stable_len:
            site_type = "dynamic_added"
        else:
            site_type = "normal"
        sites.append(
            {
                "x_ref": float(cluster.x),
                "y_ref": float(cluster.y),
                "support_count": int(support_count),
                "mean_score": float(cluster.score_sum / max(cluster.n, 1)),
                "site_type": site_type,
                "first_detected_frame": int(cluster.first_frame),
                "last_detected_frame": int(cluster.last_frame),
            }
        )

    sites.sort(key=lambda site: (round(float(site["y_ref"]), 1), round(float(site["x_ref"]), 1)))
    for site_id, site in enumerate(sites):
        site["site_id"] = site_id
    return sites

