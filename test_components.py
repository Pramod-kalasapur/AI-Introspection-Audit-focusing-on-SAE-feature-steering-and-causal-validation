"""
Diagnostic script to test component loading individually.
"""
import sys
import time
from pathlib import Path

print("="*60)
print("COMPONENT LOAD TEST")
print("="*60)

# Test 1: Load config
print("\n[1/6] Loading config...")
try:
    from config import MODEL_CONFIG, SAE_CONFIG, EXPERIMENT_CONFIG
    print(f"  ✓ Config loaded")
    print(f"    Model: {MODEL_CONFIG['model_name']}")
    print(f"    SAE Release: {SAE_CONFIG['release']}")
except Exception as e:
    print(f"  ✗ Config failed: {e}")
    sys.exit(1)

# Test 2: Import torch
print("\n[2/6] Importing torch...")
try:
    import torch
    print(f"  ✓ PyTorch {torch.__version__}")
    if torch.cuda.is_available():
        print(f"    GPU: {torch.cuda.get_device_name(0)}")
    else:
        print(f"    GPU: Not available (using CPU)")
except Exception as e:
    print(f"  ✗ PyTorch import failed: {e}")
    sys.exit(1)

# Test 3: Import transformer_lens
print("\n[3/6] Importing transformer-lens...")
start = time.time()
try:
    from transformer_lens import HookedTransformer
    elapsed = time.time() - start
    print(f"  ✓ TransformerLens imported ({elapsed:.1f}s)")
except Exception as e:
    print(f"  ✗ TransformerLens import failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Import SAE lens
print("\n[4/6] Importing sae-lens...")
start = time.time()
try:
    from sae_lens import SAE
    elapsed = time.time() - start
    print(f"  ✓ SAELens imported ({elapsed:.1f}s)")
except Exception as e:
    print(f"  ✗ SAELens import failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: Import project modules  
print("\n[5/6] Importing project modules...")
try:
    from src.feature_registry import FeatureRegistry
    from src.auditor import IntrospectionAuditor
    print(f"  ✓ Project modules imported")
    
    # Test feature registry
    registry = FeatureRegistry()
    print(f"    - FeatureRegistry: {len(registry.list_features())} features")
    print(f"      Features: {registry.list_features()}")
except Exception as e:
    print(f"  ✗ Project modules import failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 6: Load model (this is the heavy one)
print("\n[6/6] Loading model...")
print(f"  This will take 2-5 minutes on first run...")
start = time.time()
try:
    from src.model_loader import ModelLoader
    loader = ModelLoader(
        model_name=MODEL_CONFIG['model_name'],
        device=MODEL_CONFIG['device'],
        dtype=MODEL_CONFIG['dtype']
    )
    model = loader.load()
    elapsed = time.time() - start
    print(f"  ✓ Model loaded ({elapsed:.1f}s)")
except Exception as e:
    print(f"  ✗ Model loading failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*60)
print("ALL COMPONENTS LOADED SUCCESSFULLY")
print("="*60)
