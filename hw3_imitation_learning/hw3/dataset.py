"""Dataset utilities for SO-100 teleop imitation learning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import zarr
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Normalizer:
    """Feature-wise normalizer for states and actions."""

    state_mean: np.ndarray
    state_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray

    @staticmethod
    def _safe_std(std: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        return np.maximum(std, eps)

    @classmethod
    def from_data(cls, states: np.ndarray, actions: np.ndarray) -> "Normalizer":
        state_mean = states.mean(axis=0)
        state_std = cls._safe_std(states.std(axis=0))
        action_mean = actions.mean(axis=0)
        action_std = cls._safe_std(actions.std(axis=0))
        return cls(state_mean, state_std, action_mean, action_std)

    def normalize_state(self, state: np.ndarray) -> np.ndarray:
        return (state - self.state_mean) / self.state_std

    def normalize_action(self, action: np.ndarray) -> np.ndarray:
        return (action - self.action_mean) / self.action_std

    def denormalize_action(self, action: np.ndarray) -> np.ndarray:
        return action * self.action_std + self.action_mean


def _parse_key_spec(spec: str) -> tuple[str, slice]:
    """Parse a key spec like ``"state_cube[:3]"`` into (key, col_slice).

    Supports slicing notations: ``key``, ``key[:N]``, ``key[M:]``, ``key[M:N]``.
    Returns the array name and a column slice to apply on axis=1.
    """
    if "[" not in spec:
        return spec, slice(None)
    name, rest = spec.split("[", 1)
    rest = rest.rstrip("]")
    parts = rest.split(":")
    if len(parts) == 2:
        start = int(parts[0]) if parts[0] else None
        stop = int(parts[1]) if parts[1] else None
        return name, slice(start, stop)
    raise ValueError(
        f"Invalid key spec: {spec!r}  (expected 'key', 'key[:N]', 'key[M:]', or 'key[M:N]')"
    )


def load_zarr(
    zarr_path: Path,
    state_keys: list[str] | None = None,
    action_keys: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load states, actions, and episode_ends from a processed .zarr.

    Args:
        zarr_path: Path to the processed .zarr store.
        state_keys: List of data array key specs to concatenate as the state.
            Each entry can include an optional column slice, e.g.
            ``["state_ee_xyz", "state_cube[:3]"]``.
            If ``None``, falls back to the ``state_key`` attribute in the zarr metadata.
        action_keys: List of data array key specs to concatenate as the action.
            Supports column slicing, e.g. ``["action_ee_xyz", "action_gripper"]``.
            If ``None``, falls back to the ``action_key`` attribute in the zarr metadata.

    Returns:
        states, actions, episode_ends
    """
    root = zarr.open_group(str(zarr_path), mode="r")
    data = root["data"]

    # ── states: concatenate one or more arrays ────────────────────────
    if state_keys is None:
        sk = root.attrs.get("state_key", "state")
        state_keys = [sk]

    state_parts: list[np.ndarray] = []
    for spec in state_keys:
        name, col_slice = _parse_key_spec(spec)
        arr = np.asarray(data[name][:], dtype=np.float32)
        state_parts.append(arr[:, col_slice] if col_slice != slice(None) else arr)
    states = (
        np.concatenate(state_parts, axis=1) if len(state_parts) > 1 else state_parts[0]
    )

    # ── actions: concatenate one or more arrays ───────────────────────
    if action_keys is None:
        ak = root.attrs.get("action_key", "action")
        action_keys = [ak]

    action_parts: list[np.ndarray] = []
    for spec in action_keys:
        act_name, act_slice = _parse_key_spec(spec)
        arr = np.asarray(data[act_name][:], dtype=np.float32)
        action_parts.append(arr[:, act_slice] if act_slice != slice(None) else arr)
    actions = (
        np.concatenate(action_parts, axis=1)
        if len(action_parts) > 1
        else action_parts[0]
    )

    episode_ends = np.asarray(root["meta"]["episode_ends"][:], dtype=np.int64)

    return states, actions, episode_ends


def load_and_merge_zarrs(
    zarr_paths: list[Path],
    state_keys: list[str] | None = None,
    action_keys: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load and concatenate data from multiple processed .zarr stores.

    Each zarr store is loaded independently via :func:`load_zarr` and the
    results are concatenated.  Episode-end indices are shifted so they remain
    globally correct after concatenation.

    Returns the same ``(states, actions, episode_ends)`` tuple
    as :func:`load_zarr`.
    """
    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    all_ep_ends: list[np.ndarray] = []
    offset = 0

    for zp in zarr_paths:
        states, actions, ep_ends = load_zarr(
            zp, state_keys=state_keys, action_keys=action_keys,
        )
        all_states.append(states)
        all_actions.append(actions)
        all_ep_ends.append(ep_ends + offset)
        offset += states.shape[0]

    merged_states = np.concatenate(all_states, axis=0)
    merged_actions = np.concatenate(all_actions, axis=0)
    merged_ep_ends = np.concatenate(all_ep_ends, axis=0)

    return merged_states, merged_actions, merged_ep_ends


def build_valid_indices(episode_ends: np.ndarray, chunk_size: int) -> np.ndarray:
    """Return flat indices where a full action chunk of length ``chunk_size`` fits.

    For each episode [start, end) we keep indices start … (end - chunk_size).
    """
    starts = np.concatenate(([0], episode_ends[:-1]))
    indices: list[int] = []
    for start, end in zip(starts, episode_ends, strict=True):
        last_start = end - chunk_size
        if last_start < start:
            continue
        indices.extend(range(start, last_start + 1))
    return np.asarray(indices, dtype=np.int64)


def infer_goal_permutation_slices(
    state_keys: list[str],
    zarr_path: Path,
) -> tuple[tuple[slice, slice, slice], slice]:
    """Infer cube-block slices and the goal-onehot slice from state keys.

    Supports both compact cube specs (``original_pos_cube_red[:3]``) and full
    cube specs (``original_pos_cube_red``).  The three cube blocks must be
    contiguous and in red/green/blue order.
    """
    if not state_keys:
        raise ValueError("goal permutation requires explicit --state-keys")

    root = zarr.open_group(str(zarr_path), mode="r")
    data = root["data"]

    spans: dict[str, tuple[int, int]] = {}
    offset = 0
    for spec in state_keys:
        name, col_slice = _parse_key_spec(spec)
        width = int(data[name].shape[1])
        length = len(range(*col_slice.indices(width)))
        spans[name] = (offset, offset + length)
        offset += length

    names = [
        "original_pos_cube_red",
        "original_pos_cube_green",
        "original_pos_cube_blue",
    ]
    missing = [name for name in names if name not in spans]
    if missing:
        raise ValueError(f"Missing multicube state keys for goal permutation: {missing}")
    if "state_goal" not in spans:
        raise ValueError("Missing state_goal for goal permutation")

    starts = [spans[name][0] for name in names]
    stops = [spans[name][1] for name in names]
    widths = [stop - start for start, stop in zip(starts, stops, strict=True)]
    if len(set(widths)) != 1:
        raise ValueError(f"Cube blocks must have equal width, got {widths}")
    for index in range(2):
        if starts[index + 1] != stops[index]:
            raise ValueError("Cube blocks must be contiguous and ordered red/green/blue")

    goal_start, goal_stop = spans["state_goal"]
    if goal_stop - goal_start != 3:
        raise ValueError(f"state_goal must have 3 columns, got {goal_stop - goal_start}")

    cube_slices = tuple(
        slice(start, stop) for start, stop in zip(starts, stops, strict=True)
    )
    return cube_slices, slice(goal_start, goal_stop)


class SO100ChunkDataset(Dataset):
    """Dataset of (state, action_chunk) pairs with a sliding window of size H.

    Each sample consists of:
        state:        (state_dim,)             - state at timestep t
        action_chunk: (chunk_size, action_dim) - actions [t, t+1, …, t+H-1]

    ``goal_permute=False`` keeps the original behavior exactly.  When enabled,
    a random permutation of the three colour slots is applied to the goal
    one-hot and the matching cube blocks; the action chunk is unchanged.
    """

    def __init__(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        episode_ends: np.ndarray,
        chunk_size: int,
        normalizer: Normalizer | None = None,
        indices: np.ndarray | None = None,
        goal_permute: bool = False,
        cube_slices: tuple[slice, slice, slice] | None = None,
        goal_slice: slice | None = None,
        seed: int | None = None,
    ) -> None:
        self.states = states
        self.actions = actions
        self.chunk_size = chunk_size
        self.normalizer = normalizer
        self.indices = (
            build_valid_indices(episode_ends, chunk_size)
            if indices is None
            else np.asarray(indices, dtype=np.int64)
        )
        self.goal_permute = goal_permute
        self.cube_slices = cube_slices
        self.goal_slice = goal_slice

        if goal_permute:
            if cube_slices is None or goal_slice is None:
                raise ValueError(
                    "goal_permute=True requires cube_slices and goal_slice"
                )
            if len(cube_slices) != 3:
                raise ValueError("cube_slices must contain three slices")
            widths = [
                len(range(*cube_slice.indices(states.shape[1])))
                for cube_slice in cube_slices
            ]
            if len(set(widths)) != 1 or widths[0] <= 0:
                raise ValueError(f"cube slices must have equal positive width, got {widths}")
            if len(range(*goal_slice.indices(states.shape[1]))) != 3:
                raise ValueError("goal_slice must select exactly three columns")
            self._rng = np.random.default_rng(seed)
        else:
            self._rng = None

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        t = int(self.indices[idx])

        # Default path: exactly the original no-augmentation behavior.
        if not self.goal_permute:
            state = self.states[t]
        else:
            state = self.states[t].copy()
            permutation = self._rng.permutation(3)

            goal = state[self.goal_slice].copy()
            state[self.goal_slice] = goal[permutation]

            cube_blocks = [state[cube_slice].copy() for cube_slice in self.cube_slices]
            for destination, source in zip(
                self.cube_slices, permutation, strict=True
            ):
                state[destination] = cube_blocks[source]

        action_chunk = self.actions[t : t + self.chunk_size]

        if self.normalizer is not None:
            state = self.normalizer.normalize_state(state)
            action_chunk = self.normalizer.normalize_action(action_chunk)

        state_t = torch.from_numpy(state).float()
        action_t = torch.from_numpy(action_chunk).float()

        return state_t, action_t
