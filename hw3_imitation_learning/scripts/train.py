"""Training script for SO-100 action-chunking imitation learning.

Imports a model from hw3.model and trains it on
state -> action-chunk prediction using the processed zarr dataset.

Usage:
    python scripts/train.py --zarr datasets/processed/single_cube/processed_ee_xyz.zarr \
        --state-keys ... \
        --action-keys ...
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import zarr as zarr_lib
from hw3.dataset import (
    Normalizer,
    SO100ChunkDataset,
    build_valid_indices,
    infer_goal_permutation_slices,
    load_and_merge_zarrs,
    load_zarr,
)
from hw3.model import BasePolicy, build_policy

# TODO: Any imports you want from torch or other libraries we use. Not allowed: libraries we don't use
from torch.utils.data import DataLoader, random_split

# TODO: Choose your own hyperparameters!
EPOCHS = 400
BATCH_SIZE = 64
LR = 5e-5
WEIGHT_DECAY = 1e-4
VAL_SPLIT = 0.1

D_MODEL = 256
DEPTH = 3


def train_one_epoch(
    model: BasePolicy,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        states, action_chunks = batch
        # TODO: Implement the training step for one batch here.
        # This mostly: Get states and action_chunks onto the correct device, compute the loss, and step the optimizer.
        states = states.to(device)
        action_chunks = action_chunks.to(device)

        optimizer.zero_grad(set_to_none=True)

        loss = model.compute_loss(states, action_chunks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(
    model: BasePolicy,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        states, action_chunks = batch
        # TODO: Implement the evaluation step for one batch here.
        states = states.to(device)
        action_chunks = action_chunks.to(device)

        loss = model.compute_loss(states, action_chunks)
        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def main() -> None:
    # TODO: You may add any cli arguments that make life easier for you like learning rate etc.
    parser = argparse.ArgumentParser(description="Train action-chunking policy.")
    parser.add_argument(
        "--zarr", type=Path, required=True, help="Path to processed .zarr store."
    )
    parser.add_argument(
        "--extra-zarr", nargs="+", help="Path to additional processed .zarr stores."
    )
    parser.add_argument(
        "--policy",
        choices=["obstacle", "multitask"],
        default="obstacle",
        help="Policy type: 'obstacle' for single-cube obstacle scene, 'multitask' for multicube (default: obstacle).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=16,
        help="Action chunk horizon H (default: 16).",
    )
    parser.add_argument(
        "--state-keys",
        nargs="+",
        default=None,
        help='State array key specs to concatenate, e.g. state_ee_xyz state_gripper "state_cube[:3]". '
        "Supports column slicing with [:N], [M:], [M:N]. "
        "If omitted, uses the state_key attribute from the zarr metadata.",
    )
    parser.add_argument(
        "--action-keys",
        nargs="+",
        default=None,
        help="Action array key specs to concatenate, e.g. action_ee_xyz action_gripper. "
        "Supports column slicing with [:N], [M:], [M:N]. "
        "If omitted, uses the action_key attribute from the zarr metadata.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")

    # Add your own hyperparameters here
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--val-split", type=float, default=VAL_SPLIT)
    parser.add_argument(
        "--hidden-dim", "--hidden_dim", dest="hidden_dim", type=int, default=D_MODEL
    )
    parser.add_argument("--depth", type=int, default=DEPTH)
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="Dropout used by MultiTaskPolicy (ignored by ObstaclePolicy).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional explicit checkpoint path (useful for grid search).",
    )
    parser.add_argument(
        "--goal-permute",
        action="store_true",
        help="Enable multicube colour permutation augmentation (multitask only).",
    )
    parser.add_argument(
        "--model-arch",
        type=str,
        default="cube_branch_mlp_fusion",
        help="Metadata label written to the checkpoint (does not change the model).",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── load data ─────────────────────────────────────────────────────
    zarr_paths = [args.zarr]
    if args.extra_zarr:
        zarr_paths.extend(args.extra_zarr)

    if len(zarr_paths) == 1:
        states, actions, ep_ends = load_zarr(
            args.zarr,
            state_keys=args.state_keys,
            action_keys=args.action_keys,
        )
    else:
        print(f"Merging {len(zarr_paths)} zarr stores: {[str(p) for p in zarr_paths]}")
        states, actions, ep_ends = load_and_merge_zarrs(
            zarr_paths,
            state_keys=args.state_keys,
            action_keys=args.action_keys,
        )
    normalizer = Normalizer.from_data(states, actions)

    # Default path: identical to the existing no-augmentation implementation.
    if not args.goal_permute:
        dataset = SO100ChunkDataset(
            states,
            actions,
            ep_ends,
            chunk_size=args.chunk_size,
            normalizer=normalizer,
        )
        print(f"Dataset: {len(dataset)} samples, chunk_size={args.chunk_size}")
        print(f"  state_dim={states.shape[1]}, action_dim={actions.shape[1]}")

        # ── train / val split ─────────────────────────────────────────
        n_val = max(1, int(len(dataset) * args.val_split))
        n_train = len(dataset) - n_val
        train_ds, val_ds = random_split(
            dataset,
            [n_train, n_val],
            generator=torch.Generator().manual_seed(args.seed),
        )
    else:
        if args.policy != "multitask":
            raise ValueError("--goal-permute is only supported for multitask policy")
        if not args.state_keys:
            raise ValueError("--goal-permute requires explicit --state-keys")
        cube_slices, goal_slice = infer_goal_permutation_slices(
            args.state_keys, args.zarr
        )
        all_indices = build_valid_indices(ep_ends, args.chunk_size)
        rng = np.random.default_rng(args.seed)
        shuffled = rng.permutation(len(all_indices))
        n_val = max(1, int(len(all_indices) * args.val_split))
        val_indices = all_indices[shuffled[:n_val]]
        train_indices = all_indices[shuffled[n_val:]]
        train_ds = SO100ChunkDataset(
            states,
            actions,
            ep_ends,
            chunk_size=args.chunk_size,
            normalizer=normalizer,
            indices=train_indices,
            goal_permute=True,
            cube_slices=cube_slices,
            goal_slice=goal_slice,
            seed=args.seed + 1,
        )
        val_ds = SO100ChunkDataset(
            states,
            actions,
            ep_ends,
            chunk_size=args.chunk_size,
            normalizer=normalizer,
            indices=val_indices,
        )
        print(
            f"Goal permutation: enabled ({len(train_ds)} train / "
            f"{len(val_ds)} val samples)"
        )
        print(f"  state_dim={states.shape[1]}, action_dim={actions.shape[1]}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    # ── model ─────────────────────────────────────────────────────────
    model = build_policy(
        args.policy,
        state_dim=states.shape[1],
        action_dim=actions.shape[1],
        # TODO: build with your desired specifications
        d_model=args.hidden_dim,
        depth=args.depth,
        chunk_size=args.chunk_size,
        dropout=args.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    # TODO: implement an optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    # ── training loop ─────────────────────────────────────────────────
    last_val_loss: float | None = None

    # Derive action space tag from action keys (e.g. "ee_xyz", "joints")
    # Checkpoint path: an explicit path is used by the grid-search script;
    # otherwise keep the original automatic naming behavior.
    if args.checkpoint is not None:
        save_path = args.checkpoint
    else:
        action_space = "unknown"
        if args.action_keys:
            for k in args.action_keys:
                base = k.split("[")[0]  # strip column slices
                if base != "action_gripper":
                    action_space = base.removeprefix("action_")
                    break

        save_name = f"best_model_{action_space}_{args.policy}.pt"

        n_dagger_eps = 0
        for zp in zarr_paths:
            z = zarr_lib.open_group(str(zp), mode="r")
            raw_dagger = z.attrs.get("num_dagger_episodes", 0)
            if isinstance(raw_dagger, (int, float)):
                n_dagger_eps += int(raw_dagger)
        if n_dagger_eps > 0:
            save_name = (
                f"best_model_{action_space}_{args.policy}_dagger{n_dagger_eps}ep.pt"
            )
        # Default: checkpoints/<task>/
        if "multi_cube" in str(args.zarr):
            ckpt_dir = Path("./checkpoints/multi_cube")
        else:
            ckpt_dir = Path("./checkpoints/single_cube")
        save_path = ckpt_dir / save_name
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss = evaluate(model, val_loader, device)
        scheduler.step()
        last_val_loss = val_loss

        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"train {train_loss:.6f} | val {val_loss:.6f}"
        )

    if last_val_loss is None:
        raise ValueError("Training did not run; --epochs must be >= 1.")

    # Save only the final epoch.  No best-validation checkpoint is kept.
    checkpoint = {
        "epoch": args.epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "normalizer": {
            "state_mean": normalizer.state_mean,
            "state_std": normalizer.state_std,
            "action_mean": normalizer.action_mean,
            "action_std": normalizer.action_std,
        },
        "d_model": args.hidden_dim,
        "depth": args.depth,
        "dropout": args.dropout,
        "model_arch": args.model_arch,
        "context_branch": False,
        "cube_latent_dim": 128,
        "robot_latent_dim": 128,
        "goal_cube_fusion_in": 512,
        "chunk_size": args.chunk_size,
        "policy_type": args.policy,
        "state_keys": args.state_keys,
        "action_keys": args.action_keys,
        "state_dim": int(states.shape[1]),
        "action_dim": int(actions.shape[1]),
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "epochs": args.epochs,
        "val_loss": last_val_loss,
    }
    if args.goal_permute:
        checkpoint["goal_permute"] = True
    torch.save(checkpoint, save_path)

    print(f"\nLast val loss: {last_val_loss:.6f}")
    print(f"Checkpoint: {save_path}")


if __name__ == "__main__":
    main()
