"""PPO runner configuration for the General-Tracking-G1 task."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from train_mimic.tasks.tracking.config.constants import (
    GENERAL_TRACKING_EXPERIMENT_NAME,
    LADDER_RL_EXPERIMENT_NAME,
)

_TEMPORAL_CNN_MODEL_CLASS = (
    "train_mimic.tasks.tracking.rl.temporal_cnn_model:TemporalCNNModel"
)
_LADDER_TEMPORAL_CNN_MODEL_CLASS = (
    "train_mimic.tasks.tracking.rl.ladder_model:LadderTemporalCNNModel"
)
_CNN_CFG: dict = {
    "output_channels": (256, 128, 64),
    "kernel_size": 3,
    "activation": "elu",
    "global_pool": "avg",
}
_LADDER_ACTOR_CNN_CFG: dict = {
    "output_channels": (256, 128, 128),
    "kernel_size": 3,
    "activation": "elu",
    "global_pool": "avg",
}
_LADDER_CRITIC_CNN_CFG: dict = {
    "output_channels": (384, 256, 128),
    "kernel_size": 3,
    "activation": "elu",
    "global_pool": "avg",
}


def make_general_tracking_ppo_runner_cfg(
    experiment_name: str = GENERAL_TRACKING_EXPERIMENT_NAME,
) -> RslRlOnPolicyRunnerCfg:
    """Create RL runner configuration for General-Tracking-G1."""
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            class_name=_TEMPORAL_CNN_MODEL_CLASS,
            hidden_dims=(2048, 1024, 512, 256, 128),
            activation="elu",
            obs_normalization=True,
            cnn_cfg=_CNN_CFG,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            class_name=_TEMPORAL_CNN_MODEL_CLASS,
            hidden_dims=(2048, 1024, 512, 256, 128),
            activation="elu",
            obs_normalization=True,
            cnn_cfg=_CNN_CFG,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.005,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=5.0e-4,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        obs_groups={
            "actor": ("actor", "actor_history"),
            "critic": ("critic", "critic_history"),
        },
        experiment_name=experiment_name,
        save_interval=2000,
        num_steps_per_env=24,
        max_iterations=30_000,
        logger="tensorboard",
        upload_model=False,
    )


def make_g1_ladder_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Create PPO with separate current, temporal, and ladder encoders."""

    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            class_name=_LADDER_TEMPORAL_CNN_MODEL_CLASS,
            hidden_dims=(2048, 1536, 768, 384, 256),
            activation="elu",
            obs_normalization=True,
            cnn_cfg=_LADDER_ACTOR_CNN_CFG,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 0.25,
                "std_range": (0.2, 0.5),
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            class_name=_LADDER_TEMPORAL_CNN_MODEL_CLASS,
            hidden_dims=(3072, 1536, 768, 384, 256),
            activation="elu",
            obs_normalization=True,
            cnn_cfg=_LADDER_CRITIC_CNN_CFG,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.005,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=3.0e-4,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        obs_groups={
            "actor": ("actor", "actor_history", "actor_ladder"),
            "critic": (
                "critic",
                "critic_history",
                "critic_ladder",
                "critic_privileged",
            ),
        },
        experiment_name=LADDER_RL_EXPERIMENT_NAME,
        save_interval=1_000,
        num_steps_per_env=24,
        max_iterations=60_000,
        logger="tensorboard",
        upload_model=False,
    )

def make_g6_ppo_runner_cfg():
    """Preserve the original algorithm and narrow only the encoders and heads."""
    cfg = make_g1_ladder_ppo_runner_cfg()
    cfg.experiment_name = "g6_ladder_rl"
    cfg.actor.hidden_dims = (512, 256, 128)
    cfg.critic.hidden_dims = (768, 512, 256)
    cfg.actor.cnn_cfg = dict(cfg.actor.cnn_cfg, output_channels=(64, 32, 32))
    cfg.critic.cnn_cfg = dict(cfg.critic.cnn_cfg, output_channels=(96, 64, 32))
    return cfg
