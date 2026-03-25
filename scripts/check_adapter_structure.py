"""Quick script to check module structure."""

from enhancerdesigner.models.enformer import EnformerWrapper
from enhancerdesigner.models.head_adapters import get_adapter_for_model

# Load model
model = EnformerWrapper.from_pretrained("EleutherAI/enformer-official-rough")
adapter = get_adapter_for_model(model, "enformer", num_tracks=20)

print("Module structure:")
for name, _ in adapter.named_modules():
    if name and ("_target" in name or "trunk" in name or "_head" in name or "enformer" in name):
        print(f"  {name}")
