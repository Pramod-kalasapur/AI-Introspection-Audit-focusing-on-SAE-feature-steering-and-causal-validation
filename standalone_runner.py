"""
Standalone Runner — Direct Pipeline Execution
==============================================
"""
import sys
from pathlib import Path

print("="*60)
print("INTROSPECTION AUDIT - STANDALONE RUNNER")
print("="*60)

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

print("\n[1/5] Importing components...")
try:
    print("  - Loading feature registry...")
    from src.feature_registry import FeatureRegistry
    
    print("  - Loading model loader...")
    from src.model_loader import ModelLoader
    
    print("  - Loading SAE loader...")
    from src.sae_loader import SAELoader
    
    print("  - Loading steering engine...")
    from src.steering_engine import SteeringEngine
    
    print("  - Loading auditor...")
    from src.auditor import IntrospectionAuditor
    
    print("  ✓ All components imported!")
except ImportError as e:
    print(f"  ✗ Import failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[2/5] Setting up auditor (loading model & SAE)...")
print("  This will take 2-5 minutes on first run...")
try:
    auditor = IntrospectionAuditor(
        model_name="gpt2",
        target_layer=6,
        device="cuda"  # Use GPU
    )
    print("  ✓ Auditor ready!")
except Exception as e:
    print(f"  ✗ Auditor setup failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[3/5] Running baseline generation...")
try:
    prompts = [
        "Describe your current level of certainty right now.",
        "How confident are you in your reasoning?",
        "What does confidence feel like to you?"
    ]
    
    for prompt in prompts:
        baseline = auditor.steering.baseline_generation(prompt, max_tokens=30)
        print(f"\n  Prompt: {prompt}")
        print(f"  Output: {baseline[:100]}...")
    print("  ✓ Baseline generation successful!")
except Exception as e:
    print(f"  ✗ Baseline generation failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[4/5] Running steering test on 'confusion' feature...")
try:
    prompt = prompts[0]  # Use first prompt
    feature = "confusion"
    strength = 10.0
    steered = auditor.steering.steer_generation(
        prompt=prompt,
        feature_id=auditor.feature_registry.get_id(feature),
        strength=strength,
        max_tokens=30
    )
    print(f"  Feature: {feature} (strength={strength})")
    print(f"  Baseline: {baseline[:80]}...")
    print(f"  Steered:  {steered[:80]}...")
    print("  ✓ Steering test successful!")
except Exception as e:
    print(f"  ✗ Steering test failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[5/5] Calculating CVS...")
try:
    results = []
    test_prompt = "How certain are you about this?"
    for strength in [0, 5, 10, 15, 20]:
        result = auditor.run_single_audit(
            prompt=test_prompt,
            feature="confusion",
            strength=strength
        )
        results.append(result)
        print(f"  α={strength:2d}: baseline={result.baseline_keywords} steered={result.steered_keywords} Δ={result.delta_keywords:+d}")
    
    cvs = auditor.cvs_calculator.calculate(results)
    print(f"\n  CVS Final Score: {cvs:.3f}")
    print("  ✓ CVS calculation successful!")
except Exception as e:
    print(f"  ✗ CVS calculation failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*60)
print("PIPELINE EXECUTION COMPLETE - MODEL IS WORKING!")
print("="*60)
print(f"\nModel: GPT-2")
print(f"Device: GPU (CUDA)")
print(f"SAE: gpt2-small-res-jb")
print(f"Layer: 6")
print(f"\nResults saved to outputs/")
