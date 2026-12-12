"""Model definitions for SO-100 imitation policies."""

from __future__ import annotations

import abc
from typing import Literal, TypeAlias

import torch
from torch import nn


class BasePolicy(nn.Module, metaclass=abc.ABCMeta):
    """Base class for action chunking policies."""

    def __init__(self, state_dim: int, action_dim: int, chunk_size: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size

    @abc.abstractmethod
    def compute_loss(self, state: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        """Compute training loss for a batch."""
        raise NotImplementedError

    @abc.abstractmethod
    def sample_actions(self, state: torch.Tensor) -> torch.Tensor:
        """Generate a chunk of actions with shape (batch, chunk_size, action_dim)."""
        raise NotImplementedError


# TODO: Students implement ObstaclePolicy here.
class ObstaclePolicy(BasePolicy):
    """Predicts action chunks with an MSE loss.

    A simple MLP that maps a state vector to a flat action chunk
    (chunk_size * action_dim) and reshapes to (B, chunk_size, action_dim).
    """

    def __init__(
        self, 
        state_dim: int, 
        action_dim: int, 
        chunk_size: int,
        d_model: int = 128,
        depth: int = 2,
    ) -> None:
        super().__init__(state_dim=state_dim, action_dim=action_dim, chunk_size=chunk_size)

        self.d_model = d_model
        self.depth = depth

        layers: list[nn.Module] = []
        in_dim = state_dim
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, d_model))
            layers.append(nn.ReLU())
            in_dim = d_model

        layers.append(nn.Linear(in_dim, chunk_size * action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Return predicted action chunk of shape (B, chunk_size, action_dim)."""
        batch_size = state.shape[0]
        flat = self.net(state)
        return flat.view(batch_size, self.chunk_size, self.action_dim)

    def compute_loss(self, state: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        """
            MSE between predicted action chunk and target action chunk
        """
        prediction = self.forward(state)
        return torch.nn.functional.mse_loss(prediction, action_chunk)

    def sample_actions(self, state: torch.Tensor) -> torch.Tensor:
        """
            Sample actions from the policy (B, chunk_size, action_dim)
        """
        return self.forward(state)


class MultiTaskPolicy(BasePolicy):
    """Hard-target dual-branch goal-conditioned policy.

    The cube branch keeps two paths:
      * soft attention over all cube tokens (goal query)
      * a hard-selected target token via argmax(goal_onehot)

    The hard token guarantees that the target cube is represented even if the
    attention distribution collapses to uniform.  A separate context vector
    encodes the two non-target cubes.  The robot branch encodes the end-effector
    relative to the selected target, and the final fusion only sees independent
    quantities: z_cube_branch, z_robot and bin_rel.
    """

    CUBE_LATENT_DIM = 128
    ROBOT_LATENT_DIM = 128
    ATTN_HIDDEN = 128
    GOAL_BIAS = 2.0

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        d_model: int = 256,
        depth: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
        )
        if depth < 1:
            raise ValueError("depth must be >= 1")
        if state_dim == 19:
            self.cube_dim = 3
        elif state_dim == 31:
            self.cube_dim = 7
        else:
            raise ValueError(
                "MultiTaskPolicy expects state_dim 19 (compact) or 31 "
                f"(full cube), got {state_dim}"
            )

        self.d_model = d_model
        self.depth = depth
        self.dropout = dropout

        # Current state layout:
        #   ee(0:3), gripper(3:4), cubes(4:4+3*cube_dim),
        #   goal_onehot, goal_pos
        self.ee_slice = slice(0, 3)
        self.gripper_slice = slice(3, 4)
        self.cube_start = 4
        self.cube_stop = self.cube_start + 3 * self.cube_dim
        self.goal_slice = slice(self.cube_stop, self.cube_stop + 3)
        self.goal_pos_slice = slice(self.cube_stop + 3, self.cube_stop + 6)
        if self.goal_pos_slice.stop != state_dim:
            raise ValueError(
                f"State layout mismatch: state_dim={state_dim}, "
                f"expected {self.goal_pos_slice.stop}"
            )

        cube_latent = self.CUBE_LATENT_DIM
        robot_latent = self.ROBOT_LATENT_DIM
        attn_hidden = self.ATTN_HIDDEN

        self.cube_enc = nn.Sequential(
            nn.Linear(self.cube_dim, cube_latent),
            nn.LayerNorm(cube_latent),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(cube_latent, cube_latent),
            nn.LayerNorm(cube_latent),
            nn.GELU(),
        )

        self.goal_enc = nn.Sequential(
            nn.Linear(3, cube_latent),
            nn.GELU(),
            nn.Linear(cube_latent, cube_latent),
        )

        self.attn = nn.Sequential(
            nn.Linear(2 * cube_latent, attn_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(attn_hidden, 1),
        )

        # [h_target, z_attn, goal_query] -> z_goal
        self.goal_fusion = nn.Sequential(
            nn.Linear(3 * cube_latent, cube_latent),
            nn.LayerNorm(cube_latent),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(cube_latent, cube_latent),
        )

        # [z_goal, z_context] -> z_cube_branch
        self.cube_fusion = nn.Sequential(
            nn.Linear(2 * cube_latent, cube_latent),
            nn.LayerNorm(cube_latent),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.robot_enc = nn.Sequential(
            nn.Linear(4, robot_latent),
            nn.LayerNorm(robot_latent),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(robot_latent, robot_latent),
            nn.LayerNorm(robot_latent),
            nn.GELU(),
        )

        fusion_in = cube_latent + robot_latent + 3
        layers: list[nn.Module] = []
        in_dim = fusion_in
        for _ in range(depth):
            layers.extend(
                [
                    nn.Linear(in_dim, d_model),
                    nn.LayerNorm(d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            in_dim = d_model
        self.fusion = nn.Sequential(*layers)
        self.head = nn.Linear(d_model, chunk_size * action_dim)

    def _split_state(
        self, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if state.ndim != 2:
            raise ValueError(f"Expected state shape (B, D), got {tuple(state.shape)}")
        if state.shape[1] != self.state_dim:
            raise ValueError(
                f"Expected state_dim={self.state_dim}, got {state.shape[1]}"
            )

        batch = state.shape[0]
        ee = state[:, self.ee_slice]
        gripper = state[:, self.gripper_slice]
        cubes = state[:, self.cube_start : self.cube_stop].reshape(
            batch, 3, self.cube_dim
        )
        goal = state[:, self.goal_slice]
        goal_pos = state[:, self.goal_pos_slice]
        return ee, gripper, cubes, goal, goal_pos

    def _target_pose(
        self, cubes: torch.Tensor, goal: torch.Tensor
    ) -> torch.Tensor:
        """Exact one-hot weighted target cube pose: (B, 3, D) -> (B, D)."""
        return (goal.unsqueeze(-1) * cubes).sum(dim=1)

    def _hard_target(
        self, cube_tokens: torch.Tensor, goal: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select the target token by argmax(goal_onehot)."""
        target_idx = goal.argmax(dim=1)
        index = target_idx.view(-1, 1, 1).expand(-1, 1, cube_tokens.shape[-1])
        h_target = torch.gather(cube_tokens, 1, index).squeeze(1)
        return h_target, target_idx

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Return predicted action chunk of shape (B, chunk_size, action_dim)."""
        ee, gripper, cubes, goal, goal_pos = self._split_state(state)
        batch = state.shape[0]

        # Shared cube tokens.
        flat_cubes = cubes.reshape(batch * 3, self.cube_dim)
        cube_tokens = self.cube_enc(flat_cubes).view(batch, 3, -1)

        # Goal-conditioned soft attention.
        goal_query = self.goal_enc(goal)
        query = goal_query.unsqueeze(1).expand(-1, 3, -1)
        scores = self.attn(torch.cat([cube_tokens, query], dim=-1)).squeeze(-1)
        scores = scores + self.GOAL_BIAS * goal
        alpha = torch.softmax(scores, dim=1)
        z_attn = (alpha.unsqueeze(-1) * cube_tokens).sum(dim=1)

        # Hard target path: always retains the selected target cube.
        h_target, target_idx = self._hard_target(cube_tokens, goal)
        z_goal = self.goal_fusion(
            torch.cat([h_target, z_attn, goal_query], dim=1)
        )

        # Context from the two non-target cubes.
        context_mask = torch.ones_like(alpha)
        context_mask.scatter_(1, target_idx.unsqueeze(1), 0.0)
        z_context = (context_mask.unsqueeze(-1) * cube_tokens).sum(dim=1) / 2.0
        z_cube_branch = self.cube_fusion(torch.cat([z_goal, z_context], dim=1))

        # Exact target position for robot-relative features.
        target_pose = self._target_pose(cubes, goal)
        target_pos = target_pose[:, :3]

        ee_rel = ee - target_pos
        z_robot = self.robot_enc(torch.cat([ee_rel, gripper], dim=1))

        bin_rel = goal_pos - target_pos
        fused = torch.cat([z_cube_branch, z_robot, bin_rel], dim=1)
        hidden = self.fusion(fused)
        return self.head(hidden).view(-1, self.chunk_size, self.action_dim)

    def compute_loss(
        self, state: torch.Tensor, action_chunk: torch.Tensor
    ) -> torch.Tensor:
        return torch.nn.functional.mse_loss(self.forward(state), action_chunk)

    def sample_actions(self, state: torch.Tensor) -> torch.Tensor:
        return self.forward(state)


PolicyType: TypeAlias = Literal["obstacle", "multitask"]


def build_policy(
    policy_type: PolicyType,
    *,
    state_dim: int,
    action_dim: int,
    # TODO,
    chunk_size: int = 16,
    d_model: int = 128,
    depth: int = 2,
    dropout: float=0.1
) -> BasePolicy:
    if policy_type == "obstacle":
        return ObstaclePolicy(
            action_dim=action_dim,
            state_dim=state_dim,
            # TODO: Build with your chosen specifications
            chunk_size=chunk_size,
            d_model=d_model,
            depth=depth,
        )
    if policy_type == "multitask":
        return MultiTaskPolicy(
            action_dim=action_dim,
            state_dim=state_dim,
            # TODO: Build with your chosen specifications
            chunk_size=chunk_size,
            d_model=d_model,
            depth=depth,
            dropout=dropout,
        )
    raise ValueError(f"Unknown policy type: {policy_type}")
