from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


RGB_MARKER = b"XPL-RGB1"


def has_rgb_marker(buffer: bytes) -> bool:
    """Find XPolicyLab's JPEG COM marker before the entropy-coded payload."""
    view = memoryview(buffer.rstrip(b"\0")).cast("B")
    if len(view) < 4 or view[0] != 0xFF or view[1] != 0xD8:
        return False
    offset = 2
    while offset + 4 <= len(view):
        if view[offset] != 0xFF:
            return False
        marker = view[offset + 1]
        if marker == 0xFF:
            offset += 1
            continue
        if marker == 0xDA:
            return False
        if marker in (0x00, 0x01, 0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            offset += 2
            continue
        length = (view[offset + 2] << 8) | view[offset + 3]
        if length < 2:
            return False
        if marker == 0xFE and bytes(view[offset + 4 : offset + 2 + length]) == RGB_MARKER:
            return True
        offset += 2 + length
    return False


def decode_image(buffer: bytes | np.ndarray) -> np.ndarray:
    """Decode both legacy and XPL-RGB1 RoboTwin buffers to RGB.

    The format behavior follows XPolicyLab's MIT-licensed process_data helper.
    """
    if isinstance(buffer, np.ndarray) and buffer.ndim >= 3:
        return buffer
    raw = buffer.tobytes() if isinstance(buffer, np.ndarray) else bytes(buffer)
    raw = raw.rstrip(b"\0")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode RoboTwin image buffer")
    if has_rgb_marker(raw):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def image_tensor(image: np.ndarray, size: int, *, fisheye: bool = False) -> torch.Tensor:
    if fisheye:
        image = fisheye_warp(image)
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    values = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255
    return (values - 0.5) / 0.5


def fisheye_warp(image: np.ndarray, strength: float = 0.22) -> np.ndarray:
    """Deterministic wide-angle proxy used only in the camera-shift stress test."""
    height, width = image.shape[:2]
    y, x = np.mgrid[-1:1:complex(height), -1:1:complex(width)]
    radius2 = x * x + y * y
    scale = 1 + strength * radius2
    map_x = ((x / scale + 1) * (width - 1) / 2).astype(np.float32)
    map_y = ((y / scale + 1) * (height - 1) / 2).astype(np.float32)
    return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _state(file: h5py.File, index: int) -> np.ndarray:
    return np.concatenate(
        (
            file["state/left_arm_joint_states"][index],
            file["state/left_ee_joint_states"][index],
            file["state/right_arm_joint_states"][index],
            file["state/right_ee_joint_states"][index],
        )
    ).astype(np.float32)


def _action(file: h5py.File, start: int, stop: int) -> np.ndarray:
    return np.concatenate(
        (
            file["action/left_arm_joint_states"][start:stop],
            file["action/left_ee_joint_states"][start:stop],
            file["action/right_arm_joint_states"][start:stop],
            file["action/right_ee_joint_states"][start:stop],
        ),
        axis=-1,
    ).astype(np.float32)


def initial_block_centroid(path: Path, camera: str = "cam_head") -> tuple[float, float]:
    with h5py.File(path, "r") as file:
        image = decode_image(file[f"vision/{camera}/colors"][0])
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    lower = cv2.inRange(hsv, (0, 80, 60), (12, 255, 255))
    upper = cv2.inRange(hsv, (165, 80, 60), (179, 255, 255))
    mask = lower | upper
    moments = cv2.moments(mask)
    if moments["m00"] <= 0:
        return (0.5, 0.5)
    return (
        float(moments["m10"] / moments["m00"] / image.shape[1]),
        float(moments["m01"] / moments["m00"] / image.shape[0]),
    )


@dataclass(frozen=True)
class EpisodeRecord:
    path: str
    frames: int
    centroid_x: float
    centroid_y: float


@dataclass(frozen=True)
class Normalization:
    state_mean: tuple[float, ...]
    state_std: tuple[float, ...]
    action_mean: tuple[float, ...]
    action_std: tuple[float, ...]
    action_low: tuple[float, ...] = ()
    action_high: tuple[float, ...] = ()

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(self.__dict__, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> "Normalization":
        values = json.loads(path.read_text(encoding="utf-8"))
        return cls(**{key: tuple(value) for key, value in values.items()})


def fit_normalization(records: Sequence[EpisodeRecord], episode_indices: Sequence[int]) -> Normalization:
    states, actions = [], []
    for episode in episode_indices:
        with h5py.File(records[episode].path, "r") as file:
            length = records[episode].frames
            states.append(np.stack([_state(file, index) for index in range(length)]))
            actions.append(_action(file, 0, length))
    state = np.concatenate(states)
    action = np.concatenate(actions)
    state_std = state.std(axis=0).clip(1e-4)
    action_std = action.std(axis=0).clip(1e-4)
    return Normalization(
        tuple(float(x) for x in state.mean(axis=0)),
        tuple(float(x) for x in state_std),
        tuple(float(x) for x in action.mean(axis=0)),
        tuple(float(x) for x in action_std),
        tuple(float(x) for x in action.min(axis=0)),
        tuple(float(x) for x in action.max(axis=0)),
    )


def build_index(root: Path, output: Path) -> list[EpisodeRecord]:
    records = []
    for path in sorted(root.rglob("*.hdf5")):
        with h5py.File(path, "r") as file:
            frames = int(file["action/left_arm_joint_states"].shape[0])
        x, y = initial_block_centroid(path)
        records.append(EpisodeRecord(str(path.resolve()), frames, x, y))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps([record.__dict__ for record in records], indent=2) + "\n", encoding="utf-8")
    return records


def load_index(path: Path) -> list[EpisodeRecord]:
    return [EpisodeRecord(**item) for item in json.loads(path.read_text(encoding="utf-8"))]


def spatial_split(records: Sequence[EpisodeRecord], train_episodes: int, seed: int = 47) -> tuple[list[int], list[int]]:
    """Train centrally and hold out spatial extremes for an explicit OOD test."""
    if not 0 < train_episodes < len(records):
        raise ValueError("train_episodes must leave at least one held-out episode")
    coordinates = np.array([(record.centroid_x, record.centroid_y) for record in records])
    center = np.median(coordinates, axis=0)
    scale = np.quantile(np.abs(coordinates - center), 0.75, axis=0).clip(1e-4)
    radius = np.linalg.norm((coordinates - center) / scale, axis=1)
    jitter = np.random.default_rng(seed).uniform(0, 1e-6, size=len(records))
    order = np.argsort(radius + jitter)
    train = sorted(int(index) for index in order[:train_episodes])
    test = sorted(int(index) for index in order[train_episodes:])
    return train, test


def canonical_goal_episode(records: Sequence[EpisodeRecord], train_indices: Sequence[int]) -> int:
    """Choose one training-only terminal observation as the deployment goal.

    The medoid in initial-block image coordinates is deterministic and avoids
    selecting a held-out reset or tuning the goal reference on test results.
    """
    if not train_indices:
        raise ValueError("train_indices must contain at least one episode")
    coordinates = np.asarray(
        [(records[index].centroid_x, records[index].centroid_y) for index in train_indices],
        dtype=np.float64,
    )
    distances = np.linalg.norm(coordinates[:, None] - coordinates[None, :], axis=-1).sum(axis=1)
    return int(train_indices[int(np.argmin(distances))])


def goal_reference(
    records: Sequence[EpisodeRecord],
    episode: int,
    cameras: Sequence[str] = ("cam_head", "cam_left_wrist", "cam_right_wrist"),
) -> dict[str, torch.Tensor]:
    """Materialize the fixed deployment goal so a run is path-independent."""
    with h5py.File(records[episode].path, "r") as file:
        index = records[episode].frames - 1
        images = np.stack(
            [decode_image(file[f"vision/{camera}/colors"][index]) for camera in cameras]
        )
        state = _state(file, index)
    return {
        "images_rgb_uint8": torch.from_numpy(np.ascontiguousarray(images)),
        "state": torch.from_numpy(state),
        "episode": torch.tensor(episode, dtype=torch.int64),
    }


class RoboTwinWindows(Dataset):
    def __init__(
        self,
        records: Sequence[EpisodeRecord],
        episode_indices: Sequence[int],
        *,
        cameras: Sequence[str] = ("cam_head", "cam_left_wrist", "cam_right_wrist"),
        image_size: int = 128,
        action_horizon: int = 16,
        stride: int = 4,
        fisheye: bool = False,
        normalization: Normalization | None = None,
        goal_episode: int | None = None,
    ) -> None:
        self.records = list(records)
        self.episode_indices = list(episode_indices)
        self.cameras = tuple(cameras)
        self.image_size = image_size
        self.action_horizon = action_horizon
        self.fisheye = fisheye
        self.normalization = normalization
        self.goal_episode = goal_episode
        if goal_episode is not None and not 0 <= goal_episode < len(self.records):
            raise ValueError("goal_episode is outside the indexed episodes")
        self.samples: list[tuple[int, int]] = []
        for episode in self.episode_indices:
            last = self.records[episode].frames - action_horizon
            self.samples.extend((episode, start) for start in range(0, max(last, 0), stride))
        if not self.samples:
            raise ValueError("No valid windows; reduce action_horizon or check the index")
        self._handles: dict[str, h5py.File] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def _file(self, path: str) -> h5py.File:
        handle = self._handles.get(path)
        if handle is None:
            handle = h5py.File(path, "r")
            self._handles[path] = handle
        return handle

    def _images(self, file: h5py.File, index: int) -> torch.Tensor:
        frames = [
            image_tensor(decode_image(file[f"vision/{camera}/colors"][index]), self.image_size, fisheye=self.fisheye)
            for camera in self.cameras
        ]
        return torch.stack(frames)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        episode, start = self.samples[item]
        file = self._file(self.records[episode].path)
        successor = start + self.action_horizon
        goal_episode = episode if self.goal_episode is None else self.goal_episode
        goal_file = self._file(self.records[goal_episode].path)
        goal = self.records[goal_episode].frames - 1
        previous = np.zeros(14, np.float32) if start == 0 else _action(file, start - 1, start)[0]
        state = _state(file, start)
        next_state = _state(file, successor)
        goal_state = _state(goal_file, goal)
        action = _action(file, start, successor)
        if self.normalization is not None:
            state_mean = np.asarray(self.normalization.state_mean, dtype=np.float32)
            state_std = np.asarray(self.normalization.state_std, dtype=np.float32)
            action_mean = np.asarray(self.normalization.action_mean, dtype=np.float32)
            action_std = np.asarray(self.normalization.action_std, dtype=np.float32)
            state = (state - state_mean) / state_std
            next_state = (next_state - state_mean) / state_std
            goal_state = (goal_state - state_mean) / state_std
            action = (action - action_mean) / action_std
            previous = (previous - action_mean) / action_std
        return {
            "images": self._images(file, start),
            "next_images": self._images(file, successor),
            "goal_images": self._images(goal_file, goal),
            "state": torch.from_numpy(state),
            "next_state": torch.from_numpy(next_state),
            "goal_state": torch.from_numpy(goal_state),
            "action": torch.from_numpy(action),
            "previous_action": torch.from_numpy(previous),
            "episode": torch.tensor(episode),
            "start": torch.tensor(start),
            "goal_episode": torch.tensor(goal_episode),
        }

    def __del__(self) -> None:
        for handle in getattr(self, "_handles", {}).values():
            try:
                handle.close()
            except Exception:
                pass
