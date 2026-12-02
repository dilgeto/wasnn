"""Starting hyperparameters per task (applied as CLI defaults).

They are reasonable starting points, not optimal ones: it was checked that each task runs and trains (see the
README for what was verified); they were not tuned for convergence except where the README says so.
Any explicit command-line flag takes priority.
"""

PRESETS = {
    "Acrobot": dict(steps=1_000_000, gamma=0.99, epochs=10, minibatch=512, actor_lr=1e-3,
                    num_envs=16, rollout_steps=128),
    # Reward -1 per step until the goal is reached (200-step episodes): some entropy helps to
    # discover the goal.
    "MountainCarDiscrete": dict(steps=1_000_000, gamma=0.99, epochs=10, minibatch=512, actor_lr=1e-3,
                                ent_coef=0.02, num_envs=16, rollout_steps=256),
    "CarTrack": dict(steps=2_000_000, gamma=0.99, epochs=10, minibatch=1024, actor_lr=5e-4,
                     num_envs=16, rollout_steps=256),
    # 5 agents with a shared actor: each sample is 5 actor passes, hence the smaller minibatch.
    "Bottleneck": dict(steps=3_000_000, gamma=0.99, epochs=10, minibatch=512, actor_lr=5e-4,
                       num_envs=16, rollout_steps=200),
    "BipedalWalker": dict(steps=5_000_000, gamma=0.99, epochs=10, minibatch=2048, actor_lr=3e-4,
                          num_envs=32, rollout_steps=256, hidden=[128, 128], env_threads=8),
}
