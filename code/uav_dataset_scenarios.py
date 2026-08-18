from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from landing_time_window import DynamicLandingTimeWindowProblem, LandingTask


CURRENT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = CURRENT_DIR.parent
DEFAULT_DATASET_DIR = REPOSITORY_ROOT / "data" / "raw"
DEFAULT_PROCESSED_DIR = REPOSITORY_ROOT / "data" / "processed"


LOG_COLUMNS = [
    "simt",
    "id",
    "type",
    "lat",
    "lon",
    "alt",
    "tas",
    "cas",
    "vs",
    "gs",
    "distflown",
    "Temp",
    "trk",
    "hdg",
    "p",
    "rho",
    "thrust",
    "drag",
    "phase",
    "fuelflow",
]


FEATURE_FIELDNAMES = [
    "task_id",
    "source_log",
    "wind_case",
    "uav_type",
    "record_count",
    "start_time_sec",
    "arrival_time_sec",
    "duration_sec",
    "distance_m",
    "start_lat",
    "start_lon",
    "start_alt_m",
    "end_lat",
    "end_lon",
    "end_alt_m",
    "avg_gs_mps",
    "max_gs_mps",
    "avg_tas_mps",
    "min_alt_m",
    "max_alt_m",
    "end_trk_deg",
    "end_hdg_deg",
]


SCENARIO_TASK_FIELDNAMES = [
    "task_id",
    "source_task_id",
    "source_log",
    "wind_case",
    "scenario_id",
    "is_dynamic",
    "earliest",
    "target",
    "latest",
    "announced_at",
    "priority",
    "early_penalty",
    "late_penalty",
    "emergency_level",
    "battery_level_bi",
    "charging_efficiency_eta_i",
    "energy_urgency",
    "start_time_sec",
    "arrival_time_sec",
    "duration_sec",
    "distance_m",
    "start_lat",
    "start_lon",
    "end_lat",
    "end_lon",
    "avg_gs_mps",
    "max_gs_mps",
    "end_trk_deg",
    "end_hdg_deg",
]


@dataclass(frozen=True)
class ScenarioConfig:
    scenario_id: str
    source_file: str
    wind_case: str
    task_count: int
    pad_count: int
    dynamic_ratio: float
    emergency_ratio: float
    window_strength: str
    seed_offset: int
    purpose: str


DEFAULT_SCENARIOS: Dict[str, ScenarioConfig] = {
    "D1": ScenarioConfig(
        scenario_id="D1",
        source_file="20_0-0.csv",
        wind_case="20_0-0",
        task_count=20,
        pad_count=1,
        dynamic_ratio=0.20,
        emergency_ratio=0.10,
        window_strength="loose",
        seed_offset=101,
        purpose="small baseline dataset-driven scenario",
    ),
    "D2": ScenarioConfig(
        scenario_id="D2",
        source_file="20_0-10.csv",
        wind_case="20_0-10",
        task_count=50,
        pad_count=2,
        dynamic_ratio=0.30,
        emergency_ratio=0.15,
        window_strength="medium",
        seed_offset=202,
        purpose="wind disturbance adaptation scenario",
    ),
    "D3": ScenarioConfig(
        scenario_id="D3",
        source_file="20_90-10.csv",
        wind_case="20_90-10",
        task_count=100,
        pad_count=2,
        dynamic_ratio=0.35,
        emergency_ratio=0.20,
        window_strength="medium",
        seed_offset=303,
        purpose="medium-scale dynamic-task scenario",
    ),
    "D4": ScenarioConfig(
        scenario_id="D4",
        source_file="20_180-10.csv",
        wind_case="20_180-10",
        task_count=100,
        pad_count=3,
        dynamic_ratio=0.40,
        emergency_ratio=0.20,
        window_strength="tight",
        seed_offset=404,
        purpose="multi-pad coordination under reverse-wind pressure",
    ),
    "D5": ScenarioConfig(
        scenario_id="D5",
        source_file="20_270-10.csv",
        wind_case="20_270-10",
        task_count=200,
        pad_count=3,
        dynamic_ratio=0.50,
        emergency_ratio=0.30,
        window_strength="very_tight",
        seed_offset=505,
        purpose="large-scale high-dynamic high-priority stress scenario",
    ),
}


WINDOW_PROFILES: Dict[str, Dict[str, Tuple[float, float]]] = {
    "loose": {
        "normal_left": (1.5, 3.0),
        "normal_right": (2.0, 4.0),
        "emergency_left": (1.0, 2.0),
        "emergency_right": (1.5, 3.0),
    },
    "medium": {
        "normal_left": (1.0, 2.0),
        "normal_right": (1.5, 3.0),
        "emergency_left": (0.8, 1.5),
        "emergency_right": (1.0, 2.0),
    },
    "tight": {
        "normal_left": (0.8, 1.5),
        "normal_right": (1.0, 2.2),
        "emergency_left": (0.5, 1.2),
        "emergency_right": (0.8, 1.6),
    },
    "very_tight": {
        "normal_left": (0.5, 1.2),
        "normal_right": (0.8, 1.8),
        "emergency_left": (0.3, 0.8),
        "emergency_right": (0.5, 1.2),
    },
}


SEPARATION_PROFILES: Dict[str, Dict[str, float]] = {
    "loose": {"base": 0.025, "distance": 0.015, "heading": 0.015, "emergency": 0.010},
    "medium": {"base": 0.030, "distance": 0.020, "heading": 0.018, "emergency": 0.012},
    "tight": {"base": 0.035, "distance": 0.022, "heading": 0.020, "emergency": 0.015},
    "very_tight": {"base": 0.040, "distance": 0.025, "heading": 0.022, "emergency": 0.018},
}


@dataclass
class TaskAggregate:
    task_id: str
    source_log: str
    wind_case: str
    uav_type: str = ""
    record_count: int = 0
    start_time_sec: float = math.inf
    arrival_time_sec: float = -math.inf
    distance_m: float = 0.0
    start_lat: float = 0.0
    start_lon: float = 0.0
    start_alt_m: float = 0.0
    end_lat: float = 0.0
    end_lon: float = 0.0
    end_alt_m: float = 0.0
    sum_gs_mps: float = 0.0
    max_gs_mps: float = 0.0
    sum_tas_mps: float = 0.0
    min_alt_m: float = math.inf
    max_alt_m: float = -math.inf
    end_trk_deg: float = 0.0
    end_hdg_deg: float = 0.0

    def update(self, row: Sequence[str]) -> None:
        simt = float(row[0])
        lat = float(row[3])
        lon = float(row[4])
        alt = float(row[5])
        tas = float(row[6])
        gs = float(row[9])
        distflown = float(row[10])
        trk = float(row[12])
        hdg = float(row[13])

        self.record_count += 1
        self.sum_gs_mps += gs
        self.sum_tas_mps += tas
        self.max_gs_mps = max(self.max_gs_mps, gs)
        self.min_alt_m = min(self.min_alt_m, alt)
        self.max_alt_m = max(self.max_alt_m, alt)
        self.distance_m = max(self.distance_m, distflown)
        if not self.uav_type:
            self.uav_type = row[2].strip()

        if simt < self.start_time_sec:
            self.start_time_sec = simt
            self.start_lat = lat
            self.start_lon = lon
            self.start_alt_m = alt

        if simt >= self.arrival_time_sec:
            self.arrival_time_sec = simt
            self.end_lat = lat
            self.end_lon = lon
            self.end_alt_m = alt
            self.end_trk_deg = trk
            self.end_hdg_deg = hdg

    def to_feature_row(self) -> Dict[str, str]:
        count = max(1, self.record_count)
        duration = self.arrival_time_sec - self.start_time_sec
        return {
            "task_id": self.task_id,
            "source_log": self.source_log,
            "wind_case": self.wind_case,
            "uav_type": self.uav_type,
            "record_count": str(self.record_count),
            "start_time_sec": format_float(self.start_time_sec),
            "arrival_time_sec": format_float(self.arrival_time_sec),
            "duration_sec": format_float(max(0.0, duration)),
            "distance_m": format_float(self.distance_m),
            "start_lat": format_float(self.start_lat, 8),
            "start_lon": format_float(self.start_lon, 8),
            "start_alt_m": format_float(self.start_alt_m),
            "end_lat": format_float(self.end_lat, 8),
            "end_lon": format_float(self.end_lon, 8),
            "end_alt_m": format_float(self.end_alt_m),
            "avg_gs_mps": format_float(self.sum_gs_mps / count),
            "max_gs_mps": format_float(self.max_gs_mps),
            "avg_tas_mps": format_float(self.sum_tas_mps / count),
            "min_alt_m": format_float(self.min_alt_m),
            "max_alt_m": format_float(self.max_alt_m),
            "end_trk_deg": format_float(self.end_trk_deg),
            "end_hdg_deg": format_float(self.end_hdg_deg),
        }


def format_float(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def stable_task_sort_key(row: Dict[str, str]) -> Tuple[int, str]:
    task_id = row["task_id"]
    try:
        return int(task_id), task_id
    except ValueError:
        return 0, task_id


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_dict_rows(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def extract_task_features(
    source_path: Path,
    wind_case: str,
    output_path: Path,
    force: bool = False,
) -> Path:
    if output_path.exists() and not force:
        return output_path

    aggregates: Dict[str, TaskAggregate] = {}
    with source_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row:
                continue
            first_cell = row[0].strip()
            if first_cell.startswith("#") or len(row) < len(LOG_COLUMNS):
                continue

            task_id = row[1].strip()
            aggregate = aggregates.get(task_id)
            if aggregate is None:
                aggregate = TaskAggregate(
                    task_id=task_id,
                    source_log=source_path.name,
                    wind_case=wind_case,
                )
                aggregates[task_id] = aggregate
            aggregate.update(row)

    rows = [aggregate.to_feature_row() for aggregate in aggregates.values()]
    rows.sort(key=stable_task_sort_key)
    write_dict_rows(output_path, FEATURE_FIELDNAMES, rows)
    return output_path


def build_all_feature_tables(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    scenarios: Optional[Iterable[str]] = None,
    force: bool = False,
) -> Dict[str, Path]:
    selected_configs = resolve_scenarios(scenarios)
    output_paths: Dict[str, Path] = {}
    seen_sources: set[str] = set()

    for config in selected_configs:
        if config.source_file in seen_sources:
            continue
        seen_sources.add(config.source_file)
        source_path = dataset_dir / config.source_file
        if not source_path.exists():
            raise FileNotFoundError(f"missing source CSV: {source_path}")

        output_path = processed_dir / "features" / f"task_features_{config.wind_case}.csv"
        output_paths[config.wind_case] = extract_task_features(
            source_path=source_path,
            wind_case=config.wind_case,
            output_path=output_path,
            force=force,
        )

    return output_paths


def resolve_scenarios(scenarios: Optional[Iterable[str]]) -> List[ScenarioConfig]:
    if scenarios is None:
        return list(DEFAULT_SCENARIOS.values())

    configs: List[ScenarioConfig] = []
    for scenario_id in scenarios:
        normalized = scenario_id.upper()
        if normalized not in DEFAULT_SCENARIOS:
            raise ValueError(f"unsupported scenario id: {scenario_id}")
        configs.append(DEFAULT_SCENARIOS[normalized])
    return configs


def ratio_count(size: int, ratio: float) -> int:
    return max(0, min(size, int(round(size * ratio))))


def min_max_normalize(value: float, lower: float, upper: float) -> float:
    if abs(upper - lower) <= 1e-12:
        return 0.0
    return (value - lower) / (upper - lower)


def clip(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


def draw_uniform(rng: random.Random, bounds: Tuple[float, float]) -> float:
    return rng.uniform(bounds[0], bounds[1])


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_m = 6_371_000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    )
    return 2.0 * radius_m * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def angle_difference_deg(angle1: float, angle2: float) -> float:
    return abs((angle1 - angle2 + 180.0) % 360.0 - 180.0)


def build_separation_matrix(task_rows: Sequence[Dict[str, object]], window_strength: str) -> List[List[float]]:
    profile = SEPARATION_PROFILES[window_strength]
    task_count = len(task_rows)
    pair_distances: Dict[Tuple[int, int], float] = {}
    max_distance = 0.0

    for i in range(task_count):
        for j in range(i + 1, task_count):
            distance = haversine_m(
                float(task_rows[i]["end_lat"]),
                float(task_rows[i]["end_lon"]),
                float(task_rows[j]["end_lat"]),
                float(task_rows[j]["end_lon"]),
            )
            pair_distances[(i, j)] = distance
            pair_distances[(j, i)] = distance
            max_distance = max(max_distance, distance)

    matrix: List[List[float]] = []
    for i in range(task_count):
        row: List[float] = []
        for j in range(task_count):
            if i == j:
                row.append(0.0)
                continue

            normalized_distance = 0.0
            if max_distance > 1e-12:
                normalized_distance = pair_distances[(i, j)] / max_distance
            heading_gap = angle_difference_deg(
                float(task_rows[i]["end_hdg_deg"]),
                float(task_rows[j]["end_hdg_deg"]),
            )
            emergency_pair = (
                int(task_rows[i]["emergency_level"]) > 0
                or int(task_rows[j]["emergency_level"]) > 0
            )
            separation = (
                profile["base"]
                + profile["distance"] * normalized_distance
                + profile["heading"] * (heading_gap / 180.0)
                + (profile["emergency"] if emergency_pair else 0.0)
            )
            row.append(round(separation, 6))
        matrix.append(row)

    return matrix


def write_matrix_csv(path: Path, matrix: Sequence[Sequence[float]], task_ids: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["task_id", *task_ids])
        for task_id, row in zip(task_ids, matrix):
            writer.writerow([task_id, *[format_float(value, 6) for value in row]])


def build_scenario_files(
    config: ScenarioConfig,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    base_seed: int = 2026,
    force: bool = False,
) -> Tuple[Path, Path, Path]:
    scenario_dir = processed_dir / "scenarios"
    tasks_path = scenario_dir / f"{config.scenario_id}_tasks.csv"
    matrix_path = scenario_dir / f"{config.scenario_id}_separation.csv"
    metadata_path = scenario_dir / f"{config.scenario_id}_metadata.json"

    if tasks_path.exists() and matrix_path.exists() and metadata_path.exists() and not force:
        return tasks_path, matrix_path, metadata_path

    feature_path = processed_dir / "features" / f"task_features_{config.wind_case}.csv"
    if not feature_path.exists():
        raise FileNotFoundError(
            f"missing feature table: {feature_path}. Run preprocessing first."
        )

    feature_rows = [
        row
        for row in read_csv_rows(feature_path)
        if float(row["distance_m"]) > 0.0 and int(row["record_count"]) > 0
    ]
    if len(feature_rows) < config.task_count:
        raise ValueError(
            f"{config.scenario_id} needs {config.task_count} tasks, "
            f"but only {len(feature_rows)} valid tasks are available"
        )

    scenario_seed = base_seed + config.seed_offset
    rng = random.Random(scenario_seed)
    selected_rows = rng.sample(feature_rows, config.task_count)
    selected_rows.sort(key=lambda row: (float(row["arrival_time_sec"]), stable_task_sort_key(row)))

    task_count = len(selected_rows)
    all_indices = list(range(task_count))
    emergency_indices = set(rng.sample(all_indices, ratio_count(task_count, config.emergency_ratio)))
    dynamic_indices = set(rng.sample(all_indices, ratio_count(task_count, config.dynamic_ratio)))

    distances = [float(row["distance_m"]) for row in selected_rows]
    durations = [float(row["duration_sec"]) for row in selected_rows]
    min_distance, max_distance = min(distances), max(distances)
    min_duration, max_duration = min(durations), max(durations)
    min_arrival = min(float(row["arrival_time_sec"]) for row in selected_rows)
    window_profile = WINDOW_PROFILES[config.window_strength]

    scenario_rows: List[Dict[str, object]] = []
    for index, row in enumerate(selected_rows):
        is_emergency = index in emergency_indices
        is_dynamic = index in dynamic_indices
        target = (float(row["arrival_time_sec"]) - min_arrival) / 60.0
        distance_score = min_max_normalize(float(row["distance_m"]), min_distance, max_distance)
        duration_score = min_max_normalize(float(row["duration_sec"]), min_duration, max_duration)
        battery_level = 0.88 - 0.38 * distance_score - 0.22 * duration_score
        battery_level += rng.uniform(-0.04, 0.04)
        if is_emergency:
            battery_level -= rng.uniform(0.02, 0.08)
        battery_level = clip(battery_level, 0.12, 0.96)

        charging_efficiency = 0.68 + 0.08 * (1.0 - duration_score) + 0.20 * rng.random()
        if is_emergency:
            charging_efficiency += 0.03 * rng.random()
        charging_efficiency = clip(charging_efficiency, 0.60, 0.98)
        energy_urgency = clip((1.0 - battery_level) * (0.75 + 0.25 * charging_efficiency), 0.0, 1.0)

        if is_emergency:
            left = draw_uniform(rng, window_profile["emergency_left"])
            right = draw_uniform(rng, window_profile["emergency_right"])
            priority = 2.2 + 0.8 * distance_score + 0.55 * energy_urgency + 0.15 * charging_efficiency
            priority += 0.25 * rng.random()
            late_penalty = 3.0 + 1.5 * rng.random() + 0.85 * energy_urgency
        else:
            left = draw_uniform(rng, window_profile["normal_left"])
            right = draw_uniform(rng, window_profile["normal_right"])
            priority = 0.9 + 0.4 * distance_score + 0.3 * duration_score
            priority += 0.45 * energy_urgency + 0.10 * charging_efficiency
            late_penalty = 1.5 + 0.9 * rng.random() + 0.65 * energy_urgency

        left *= max(0.70, 1.0 - 0.25 * energy_urgency)
        right *= max(0.65, 1.0 - 0.30 * energy_urgency)

        earliest = max(0.0, target - left)
        latest = target + right
        early_penalty = 0.8 + 0.4 * rng.random()
        if is_dynamic:
            beta = rng.uniform(0.3, 0.8)
            announced_at = earliest + beta * max(0.0, target - earliest)
        else:
            announced_at = earliest

        scenario_rows.append(
            {
                "task_id": f"{config.scenario_id}_{index + 1:03d}",
                "source_task_id": row["task_id"],
                "source_log": row["source_log"],
                "wind_case": row["wind_case"],
                "scenario_id": config.scenario_id,
                "is_dynamic": int(is_dynamic),
                "earliest": format_float(earliest),
                "target": format_float(target),
                "latest": format_float(latest),
                "announced_at": format_float(announced_at),
                "priority": format_float(priority),
                "early_penalty": format_float(early_penalty),
                "late_penalty": format_float(late_penalty),
                "emergency_level": int(is_emergency),
                "battery_level_bi": format_float(battery_level),
                "charging_efficiency_eta_i": format_float(charging_efficiency),
                "energy_urgency": format_float(energy_urgency),
                "start_time_sec": row["start_time_sec"],
                "arrival_time_sec": row["arrival_time_sec"],
                "duration_sec": row["duration_sec"],
                "distance_m": row["distance_m"],
                "start_lat": row["start_lat"],
                "start_lon": row["start_lon"],
                "end_lat": row["end_lat"],
                "end_lon": row["end_lon"],
                "avg_gs_mps": row["avg_gs_mps"],
                "max_gs_mps": row["max_gs_mps"],
                "end_trk_deg": row["end_trk_deg"],
                "end_hdg_deg": row["end_hdg_deg"],
            }
        )

    task_ids = [str(row["task_id"]) for row in scenario_rows]
    separation_matrix = build_separation_matrix(scenario_rows, config.window_strength)
    metadata = {
        "scenario": asdict(config),
        "base_seed": base_seed,
        "scenario_seed": scenario_seed,
        "repeat_count": 30,
        "algorithm_seed_rule": "run_seed = base_seed + problem_index * 100 + repeat",
        "time_unit": "minute",
        "separation_unit": "minute",
        "selected_task_count": task_count,
        "dynamic_task_count": len(dynamic_indices),
        "emergency_task_count": len(emergency_indices),
        "battery_parameter": "battery_level_bi in (0, 1], lower values indicate stronger landing urgency",
        "charging_parameter": "charging_efficiency_eta_i in [0, 1], higher values indicate faster recharge recovery",
        "energy_embedding_rule": "b_i and eta_i are embedded into priority, time-window tightness, and late penalty",
        "battery_level_mean": round(
            sum(float(row["battery_level_bi"]) for row in scenario_rows) / task_count,
            6,
        ),
        "charging_efficiency_mean": round(
            sum(float(row["charging_efficiency_eta_i"]) for row in scenario_rows) / task_count,
            6,
        ),
        "low_battery_task_count": sum(
            1 for row in scenario_rows if float(row["battery_level_bi"]) <= 0.35
        ),
        "task_file": tasks_path.name,
        "separation_file": matrix_path.name,
    }

    write_dict_rows(tasks_path, SCENARIO_TASK_FIELDNAMES, scenario_rows)
    write_matrix_csv(matrix_path, separation_matrix, task_ids)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return tasks_path, matrix_path, metadata_path


def build_all_scenario_files(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    scenarios: Optional[Iterable[str]] = None,
    base_seed: int = 2026,
    force: bool = False,
) -> Dict[str, Tuple[Path, Path, Path]]:
    outputs: Dict[str, Tuple[Path, Path, Path]] = {}
    for config in resolve_scenarios(scenarios):
        outputs[config.scenario_id] = build_scenario_files(
            config=config,
            processed_dir=processed_dir,
            base_seed=base_seed,
            force=force,
        )
    return outputs


def read_matrix_csv(path: Path) -> Tuple[List[str], List[List[float]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        task_ids = header[1:]
        matrix: List[List[float]] = []
        for row in reader:
            matrix.append([float(value) for value in row[1:]])
    return task_ids, matrix


def load_dataset_scenario_problem(
    scenario_id: str,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
) -> Tuple[DynamicLandingTimeWindowProblem, Dict[str, object]]:
    normalized = scenario_id.upper()
    if normalized not in DEFAULT_SCENARIOS:
        raise ValueError(f"unsupported scenario id: {scenario_id}")

    scenario_dir = processed_dir / "scenarios"
    tasks_path = scenario_dir / f"{normalized}_tasks.csv"
    matrix_path = scenario_dir / f"{normalized}_separation.csv"
    metadata_path = scenario_dir / f"{normalized}_metadata.json"

    if not tasks_path.exists() or not matrix_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"missing preprocessed files for {normalized}. "
            "Run: python code/preprocess_uav_dataset.py"
        )

    rows = read_csv_rows(tasks_path)
    tasks = [
        LandingTask(
            task_id=row["task_id"],
            earliest=float(row["earliest"]),
            target=float(row["target"]),
            latest=float(row["latest"]),
            priority=float(row["priority"]),
            early_penalty=float(row["early_penalty"]),
            late_penalty=float(row["late_penalty"]),
            emergency_level=int(row["emergency_level"]),
            announced_at=float(row["announced_at"]),
            battery_level=float(row.get("battery_level_bi", 1.0)),
            charging_efficiency=float(row.get("charging_efficiency_eta_i", 1.0)),
        )
        for row in rows
    ]

    _, matrix = read_matrix_csv(matrix_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    config = DEFAULT_SCENARIOS[normalized]
    problem = DynamicLandingTimeWindowProblem(
        tasks=tasks,
        separation_matrix=matrix,
        pad_count=config.pad_count,
    )
    metadata["problem_name"] = (
        f"UAV-{normalized}-{config.wind_case}-"
        f"{config.task_count}Tasks-{config.pad_count}Pads"
    )
    return problem, metadata
