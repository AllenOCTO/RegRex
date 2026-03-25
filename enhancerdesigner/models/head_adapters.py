"""
Model adapters for finetuning.

Provides a registry pattern for wrapping models with new prediction heads
while maintaining the BaseModel interface. Supports model-specific adapters
(e.g., EnformerAdapter wrapping enformer_pytorch.HeadAdapterWrapper) and
a generic fallback for models without custom adapters.

All adapters:
- Accept a pretrained BaseModel instance and new num_tracks
- Replace the final prediction head with a randomly-initialized head
- Preserve all BaseModel interface properties and methods
- Handle integer-encoded input via forward() (not one-hot)
"""

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


class BaseAdapter(ABC, nn.Module):
    """
    Abstract base class for model adapters.
    
    All adapters wrap a pretrained model and replace its prediction head.
    They must implement the full BaseModel interface to be drop-in replacements.
    """

    def __init__(self, model: BaseModel, num_tracks: int):
        """
        Initialize adapter.
        
        Args:
            model: Pretrained model implementing BaseModel interface
            num_tracks: Number of output tracks for the new head
        """
        super().__init__()
        self.base_model = model
        self.new_num_tracks = num_tracks
        self._target_names = None  # Can be overridden by Lightning module

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with integer-encoded input."""
        ...

    @abstractmethod
    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """Forward pass with one-hot encoded input."""
        ...

    # BaseModel interface properties - delegate to wrapper or override
    @property
    def target_names(self) -> list[str] | dict[str, list[str]]:
        """Target names for new head (placeholder list)."""
        # Return custom names if set, otherwise placeholder
        if self._target_names is not None:
            return self._target_names
        return [f"track_{i}" for i in range(self.new_num_tracks)]
    
    @target_names.setter
    def target_names(self, value: list[str] | dict[str, list[str]]) -> None:
        """Allow overriding target names."""
        self._target_names = value

    @property
    def input_length(self) -> int:
        """Delegate to base model."""
        return self.base_model.input_length

    @property
    def bin_size(self) -> int:
        """Delegate to base model."""
        return self.base_model.bin_size

    @property
    def output_bins(self) -> int:
        """Delegate to base model."""
        return self.base_model.output_bins

    @property
    def num_tracks(self) -> int:
        """Number of output tracks for new head."""
        return self.new_num_tracks

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """
        Freezing structure for EnformerAdapter.
        
        The EnformerAdapter uses HeadAdapterWrapper which has:
        - adapted_model.enformer.* - the Enformer model
        - adapted_model._head - the new output head
        """
        return {
            "backbone": ["adapted_model.enformer"],
            "conv_tower": ["adapted_model.enformer._trunk"],
            "transformer": ["adapted_model.enformer._transformer"],
            "head": ["adapted_model._head"],
        }


    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """Delegate to base model's freezing structure with adjusted paths."""
        if hasattr(self.base_model, "freezing_structure"):
            # Adjust paths to account for base_model wrapper
            base_structure = self.base_model.freezing_structure
            adjusted = {}
            for group, patterns  in base_structure.items():
                adjusted[group] = [f"base_model.{p}" for p in patterns]
            return adjusted
        return {}


class EnformerAdapter(BaseAdapter):
    """
    Adapter for Enformer models using enformer_pytorch.HeadAdapterWrapper.
    
    Wraps the external HeadAdapterWrapper to conform to BaseModel interface.
    Handles one-hot conversion internally so that forward() accepts integer input.
    
    Example:
        >>> from enhancerdesigner.models.enformer import EnformerWrapper
        >>> pretrained = EnformerWrapper.from_pretrained("EleutherAI/enformer-official-rough")
        >>> adapter = EnformerAdapter(pretrained, num_tracks=50)
        >>> # Now adapter implements BaseModel and can be used for finetuning
    """

    def __init__(
        self,
        model: BaseModel,
        num_tracks: int,
        post_transformer_embed: bool = False,
    ):
        """
        Initialize Enformer adapter.
        
        Args:
            model: Pretrained Enformer model (EnformerWrapper instance)
            num_tracks: Number of output tracks for new head
            post_transformer_embed: Use embeddings after transformer (before pointwise)
        """
        super().__init__(model, num_tracks)
        
        from enformer_pytorch.finetune import HeadAdapterWrapper
        from enhancerdesigner.utils.sequence_encoding import indices_to_onehot
        
        self.indices_to_onehot = indices_to_onehot
        
        # Get the underlying enformer_pytorch model
        # EnformerWrapper stores it in .model attribute
        if hasattr(model, "model"):
            enformer_model = model.model
        else:
            raise ValueError(
                f"EnformerAdapter expects a model with .model attribute (EnformerWrapper), "
                f"got {type(model)}"
            )
        
        # Wrap with HeadAdapterWrapper
        self.adapted_model = HeadAdapterWrapper(
            enformer=enformer_model,
            num_tracks=num_tracks,
            post_transformer_embed=post_transformer_embed,
        )
        
        logger.info(f"Created EnformerAdapter with {num_tracks} output tracks")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with integer-encoded input.
        
        Args:
            x: Integer-encoded sequences [B, L]
            
        Returns:
            Predictions [B, output_bins, num_tracks]
        """
        # Convert integer encoding to one-hot
        x_onehot = self.indices_to_onehot(x)  # [B, L, 4]
        
        # HeadAdapterWrapper forward returns predictions when target=None
        return self.adapted_model(x_onehot, target=None)

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """
        Forward pass with one-hot encoded input.
        
        Args:
            x: One-hot encoded sequences [B, L, 4]
            species: Ignored for Enformer adapter (single-species)
            
        Returns:
            Predictions [B, output_bins, num_tracks]
        """
        return self.adapted_model(x, target=None)

    def compute_loss(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute loss using HeadAdapterWrapper's internal loss.
        
        This is used by process_finetune_batch for compatibility.
        
        Args:
            x: One-hot encoded sequences [B, L, 4]
            target: Target values [B, output_bins, num_tracks]
            
        Returns:
            Scalar loss tensor
        """
        return self.adapted_model(x, target=target)


class GenericHeadAdapter(BaseAdapter):
    """
    Generic adapter that replaces the final linear layer.
    
    Works for models where the last layer is a simple Linear layer.
    For more complex output heads, use model-specific adapters.
    
    Example:
        >>> from enhancerdesigner.models.dilated_cnn import DilatedCNN  
        >>> pretrained = load_dilated_cnn_from_lightning_checkpoint("checkpoint.ckpt")
        >>> adapter = GenericHeadAdapter(pretrained, num_tracks=50)
    """


class BorzoiAdapter(BaseAdapter):
    """
    Adapter for Borzoi models.
    
    Replaces the output head(s) with new randomly initialized Conv1d layers
    while preserving the pretrained backbone (trunk + transformer).
    
    Unlike Enformer which has an external HeadAdapterWrapper, Borzoi requires
    directly manipulating the model's _heads ModuleDict.
    
    Example:
        >>> from enhancerdesigner.models.borzoi import BorzoiWrapper
        >>> pretrained = BorzoiWrapper.from_pretrained("johahi/borzoi-replicate-0")
        >>> adapter = BorzoiAdapter(pretrained, num_tracks=50, species="human")
        >>> # Now adapter implements BaseModel and can be used for finetuning
    """

    def __init__(
        self,
        model: BaseModel,
        num_tracks: int,
        species: str | None = None,
        freeze_backbone: bool = True,
        **kwargs,
    ):
        """
        Initialize Borzoi adapter.
        
        Args:
            model: Pretrained Borzoi model (BorzoiWrapper instance)
            num_tracks: Number of output tracks for new head
            species: Species head to replace. If None, automatically selects:
                     - "human" if available, otherwise first available species
            freeze_backbone: If True, freeze all parameters except the new head
            **kwargs: Additional kwargs (ignored, for compatibility with other adapters)
        """
        super().__init__(model, num_tracks)
        
        # Warn about unused kwargs (e.g., post_transformer_embed from Enformer configs)
        if kwargs:
            logger.debug(f"Ignoring unused kwargs for BorzoiAdapter: {list(kwargs.keys())}")
        
        from enhancerdesigner.utils.sequence_encoding import indices_to_onehot
        
        self.indices_to_onehot = indices_to_onehot
        
        # Get the underlying borzoi_pytorch model
        # BorzoiWrapper stores it in .model attribute
        if hasattr(model, "model"):
            borzoi_model = model.model
        else:
            raise ValueError(
                f"BorzoiAdapter expects a model with .model attribute (BorzoiWrapper), "
                f"got {type(model)}"
            )
        
        # Infer species if not provided
        if not hasattr(borzoi_model, "_heads"):
            raise ValueError("Borzoi model does not have _heads attribute")
        
        available_species = list(borzoi_model._heads.keys())
        if not available_species:
            raise ValueError("Borzoi model has no output heads")
        
        if species is None:
            # Auto-select: prefer "human", otherwise use first available
            species = "human" if "human" in available_species else available_species[0]
            logger.info(f"Auto-selected species '{species}' from available: {available_species}")
        elif species not in available_species:
            raise ValueError(
                f"Species '{species}' not found in Borzoi model heads. "
                f"Available species: {available_species}"
            )
        
        self.species = species
        
        # Replace the head with a new randomly initialized one
        # Borzoi heads are Conv1d(1920, num_tracks, 1)
        old_head = borzoi_model._heads[species]
        in_channels = old_head.in_channels  # Should be 1920
        
        new_head = nn.Conv1d(
            in_channels=in_channels,
            out_channels=num_tracks,
            kernel_size=1,
        )
        
        # Replace the head in the ModuleDict
        borzoi_model._heads[species] = new_head
        
        # Store reference to the model
        self.adapted_model = model
        
        # Note: Freezing is handled by apply_freezing_config in the unified framework.
        # The freeze_backbone parameter is kept for backward compatibility but not used here.
        if freeze_backbone:
            logger.debug(
                f"freeze_backbone={freeze_backbone} (freezing will be applied via config)"
            )
        
        logger.info(
            f"Created BorzoiAdapter for species '{species}' with {num_tracks} output tracks "
            f"(in_channels={in_channels})"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with integer-encoded input.
        
        Args:
            x: Integer-encoded sequences [B, L]
            
        Returns:
            Predictions [B, output_bins, num_tracks]
        """
        # Call the adapted model (BorzoiWrapper)
        output = self.adapted_model(x)
        
        # If BorzoiWrapper returns a dict (multi-species), extract our species
        if isinstance(output, dict):
            if self.species not in output:
                raise ValueError(
                    f"Species '{self.species}' not found in model outputs. "
                    f"Available: {list(output.keys())}"
                )
            return output[self.species]
        
        # Single-species output
        return output

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """
        Forward pass with one-hot encoded input.
        
        Args:
            x: One-hot encoded sequences [B, L, 4]
            species: Ignored - uses the species set during initialization
            
        Returns:
            Predictions [B, output_bins, num_tracks]
        """
        # Use the species that was set during initialization
        return self.adapted_model.forward_onehot(x, species=self.species)

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """
        Freezing structure for BorzoiAdapter.
        
        The BorzoiAdapter modifies the BorzoiWrapper's internal model:
        - adapted_model.model._trunk - the convolutional tower
        - adapted_model.model._transformer - the transformer
        - adapted_model.model._heads.{species} - the output head for the species
        
        Note: "backbone" group should NOT be used with Borzoi as it freezes everything.
        Use "conv_tower" and "transformer" instead to freeze specific parts.
        """
        return {
            "conv_tower": ["adapted_model.model._trunk"],
            "transformer": ["adapted_model.model._transformer"],
            "head": [f"adapted_model.model._heads.{self.species}"],
        }


class GenericHeadAdapter(BaseAdapter):
    """
    Generic adapter that replaces the final linear layer.
    
    Works for models where the last layer is a simple Linear layer.
    For more complex output heads, use model-specific adapters.
    
    Example:
        >>> from enhancerdesigner.models.dilated_cnn import DilatedCNN  
        >>> pretrained = load_dilated_cnn_from_lightning_checkpoint("checkpoint.ckpt")
        >>> adapter = GenericHeadAdapter(pretrained, num_tracks=50)
    """

    def __init__(
        self,
        model: BaseModel,
        num_tracks: int,
        head_attr_name: str = "classifier",
    ):
        """
        Initialize generic adapter.
        
        Args:
            model: Pretrained model implementing BaseModel
            num_tracks: Number of output tracks for new head
            head_attr_name: Name of the attribute containing the final layer
                           Default "classifier", can also be "head", "final_conv", etc.
        """
        super().__init__(model, num_tracks)
        
        # Try to find and replace the final layer
        if not hasattr(model, head_attr_name):
            raise ValueError(
                f"Model does not have attribute '{head_attr_name}'. "
                f"Available attributes: {[name for name, _ in model.named_children()]}"
            )
        
        old_head = getattr(model, head_attr_name)
        
        # Determine input features from old head
        if isinstance(old_head, nn.Linear):
            in_features = old_head.in_features
        elif isinstance(old_head, nn.Conv1d):
            in_features = old_head.in_channels
        elif isinstance(old_head, nn.Sequential):
            # Find the last Linear or Conv1d in the sequential
            for layer in reversed(list(old_head.modules())):
                if isinstance(layer, nn.Linear):
                    in_features = layer.in_features
                    break
                elif isinstance(layer, nn.Conv1d):
                    in_features = layer.in_channels
                    break
            else:
                raise ValueError(
                    f"Could not determine input features from head: {old_head}"
                )
        else:
            raise ValueError(
                f"Unsupported head type: {type(old_head)}. "
                f"Use a model-specific adapter instead."
            )
        
        # Create new head with same architecture but different output size
        if isinstance(old_head, nn.Linear):
            new_head = nn.Linear(in_features, num_tracks)
        elif isinstance(old_head, nn.Conv1d):
            new_head = nn.Conv1d(
                in_features,
                num_tracks,
                kernel_size=old_head.kernel_size,
                stride=old_head.stride,
                padding=old_head.padding,
            )
        else:
            # For Sequential, just replace the output dimension of the last layer
            # This is a simplified approach - model-specific adapters can do better
            new_head = nn.Linear(in_features, num_tracks)
        
        # Replace the head
        setattr(model, head_attr_name, new_head)
        
        logger.info(
            f"Created GenericHeadAdapter: replaced '{head_attr_name}' "
            f"with {type(new_head).__name__}(in={in_features}, out={num_tracks})"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass delegates to base model."""
        return self.base_model(x)

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """Forward pass delegates to base model."""
        return self.base_model.forward_onehot(x, species=species)


# Adapter Registry
def get_adapter_for_model(
    model: BaseModel,
    model_type: str,
    num_tracks: int,
    **adapter_kwargs: Any,
) -> BaseAdapter:
    """
    Factory function to create the appropriate adapter for a model.
    
    Args:
        model: Pretrained model implementing BaseModel interface
        model_type: Type of adapter to create:
            - "enformer": Use EnformerAdapter (wraps HeadAdapterWrapper)
            - "alphagenome": Use AlphaGenomeAdapter (future)
            - "generic": Use GenericHeadAdapter (fallback)
        num_tracks: Number of output tracks for the new head
        **adapter_kwargs: Additional kwargs passed to adapter constructor
        
    Returns:
        Adapter instance implementing BaseModel interface
        
    Example:
        >>> adapter = get_adapter_for_model(
        ...     model=pretrained_enformer,
        ...     model_type="enformer",
        ...     num_tracks=50,
        ...     post_transformer_embed=False,
        ... )
    """
    adapters = {
        "enformer": EnformerAdapter,
        "borzoi": BorzoiAdapter,
        "generic": GenericHeadAdapter,
        # Future: "alphagenome": AlphaGenomeAdapter,
    }
    
    if model_type not in adapters:
        logger.warning(
            f"Unknown adapter type '{model_type}'. Available types: {list(adapters.keys())}. "
            f"Using 'generic' adapter as fallback."
        )
        model_type = "generic"
    
    adapter_class = adapters[model_type]
    return adapter_class(model, num_tracks, **adapter_kwargs)
