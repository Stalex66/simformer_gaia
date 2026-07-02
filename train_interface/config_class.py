from dataclasses import dataclass, field, fields


@dataclass
class SDEConfig:
    """
    SDEConfig
    Holds parameters for stochastic differential equations (SDEs):
        T: Total time
        T_min: Minimum time
        sigma_min: Minimum value for sigma
        sigma_max: Maximum value for sigma
    """
    T: float = 0.0
    T_min: float = 0.0
    sigma_min: float = 0.0
    sigma_max: float = 0.0

@dataclass
class SimformerConfig:
    """
    SimformerConfig
    Contains parameters for configuring a "Simformer" component (likely a variant of Transformer or a custom architecture):
        dim_value: Dimension for value embeddings
        dim_id: Dimension for identifier embeddings
        dim_condition: Dimension for conditional inputs
        value_embedding: Scalar-value tokenizer. One of "repeat", "linear",
            or "mlp".
    """
    dim_value: int = 0
    dim_id: int = 0
    dim_condition: int = 0
    value_embedding: str = "repeat"

@dataclass
class TransformerConfig:
    """
    TransformerConfig
    Stores parameters for Transformer-based architecture configurations:
        num_heads: Number of attention heads
        num_layers: Number of Transformer layers
        attn_size: Size of attention vectors
        widening_factor: Factor to widen feedforward layers
    """
    num_heads: int = 0
    num_layers: int = 0
    attn_size: int = 0
    widening_factor: int = 0

@dataclass
class TrainingConfig:
    """
    TrainingConfig
    Defines training-related parameters:
        epochs: Number of training epochs
        optimizer: Optimizer name. One of "adam", "adamw".
        weight_decay: AdamW decoupled weight decay. Ignored by plain Adam.
        lr_schedule: Learning-rate schedule. One of "constant", "cosine".
        lr_warmup_steps: Number of optimizer steps used for linear warmup.
        lr_decay_steps: Number of optimizer steps used for decay. If <= 0,
            the trainer uses epochs * inner_train_loop_size.
        lr_end_fraction: Final cosine learning rate as a fraction of the peak
            learning rate.
        ema_decay: Exponential moving average decay for model parameters. Set
            to 0 to disable EMA checkpointing/evaluation.
        validation_fraction: Fraction of samples held out for validation.
        validation_steps: Number of stochastic validation batches per epoch.
        validation_batch_size: Validation batch size. If <= 0, uses training
            batch_size.
        condition_probability: Per-node probability for the baseline random
            conditioning mask.
        posterior_mask_fraction: Fraction of training examples using a
            posterior-style condition mask instead of the baseline random mask.
        joint_mask_fraction: Fraction of training examples using no
            conditioning mask, i.e. explicit full-joint score training.
        posterior_condition_node_ids: Node IDs conditioned by the posterior
            mask. For the compact synthetic example these are the x-nodes.
        posterior_subset_probability: Per-node probability for selecting each
            available posterior condition node. Values below 1 train posterior
            subsets such as p(theta | x1, x3) and p(theta | x2).
        posterior_observable_feature_index: Optional node feature index used to
            gate posterior conditioning. If < 0, all posterior condition nodes
            are conditioned.
        stratified_batching: Whether to spread rare samples across training
            batches without changing their epoch-level count.
        stratified_batch_node_id: Node ID used to define the rare stratum. If
            < 0 and the data contains a logAge node, the experiment wrapper uses
            that node.
        stratified_batch_threshold: Threshold for the rare stratum,
            x[node_id] <= threshold.
        best_model_filename: Filename for the stable best-checkpoint file
            inside model_check_point_dir.
        save_epoch_checkpoints: Whether to additionally save numbered epoch
            checkpoints.
        wandb_project: If non-empty, log train/validation metrics to W&B.
        wandb_entity: Optional W&B entity.
        wandb_run_name: Optional W&B run name.
        wandb_mode: W&B mode, e.g. "offline" or "online".
    """
    epochs: int = 0
    optimizer: str = "adamw"
    weight_decay: float = 1e-4
    lr_schedule: str = "cosine"
    lr_warmup_steps: int = 500
    lr_decay_steps: int = 0
    lr_end_fraction: float = 0.05
    ema_decay: float = 0.999
    validation_fraction: float = 0.1
    validation_steps: int = 5
    validation_batch_size: int = 0
    condition_probability: float = 0.2
    posterior_mask_fraction: float = 0.5
    joint_mask_fraction: float = 0.15
    posterior_condition_node_ids: list[int] = field(default_factory=list)
    posterior_subset_probability: float = 0.7
    posterior_observable_feature_index: int = -1
    stratified_batching: bool = False
    stratified_batch_node_id: int = -1
    stratified_batch_threshold: float = 7.8
    best_model_filename: str = "best_model.pkl"
    save_epoch_checkpoints: bool = False
    wandb_project: str = ""
    wandb_entity: str = ""
    wandb_run_name: str = ""
    wandb_mode: str = "offline"

@dataclass
class DiffusionConfig:
    """
    DiffusionConfig
    Holds parameters for a diffusion process, typically in diffusion models:
        time_steps: Number of time steps
    """
    time_steps: int = 0


# Function to set the values in each configuration
def set_config_values(config, values):
    for field in fields(config):
        if field.name in values:
            setattr(config, field.name, values[field.name])
