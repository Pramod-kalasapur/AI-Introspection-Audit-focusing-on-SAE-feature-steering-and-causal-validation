import argparse
import sys
import torch
from config import MODEL_CONFIG, SAE_CONFIG, EXPERIMENT_CONFIG

def check_system():
    print("\nChecking setup...")
    print(f"  [OK] torch ({torch.__version__})")
    
    if torch.cuda.is_available():
        print(f"  [OK] GPU Detected: {torch.cuda.get_device_name(0)}")
    else:
        print("  [WARN] No GPU detected. Running on CPU (slow).")

    try:
        import transformer_lens
        import sae_lens
        print("  [OK] transformer_lens")
        print("  [OK] sae_lens")
    except ImportError as e:
        print(f"  [FAIL] Missing library: {e}")
        sys.exit(1)

def run_quick():
    """Runs a quick test with 1 prompt and 1 feature from config."""
    print("\n" + "="*60)
    print("QUICK TEST MODE: GPT-2")
    print("Testing with 1 prompt and 1 feature...")
    print("="*60)
    
    # Import your runner (assuming this file exists in your project)
    try:
        from experiments.experiment_runner import ExperimentRunner
    except ImportError as e:
        print(f"Could not import ExperimentRunner: {e}")
        print("Make sure your 'experiments' folder is correct.")
        return

    try:
        # Combine configs and pass as single argument
        config = {**MODEL_CONFIG, **SAE_CONFIG}
        runner = ExperimentRunner(config)
        runner.setup()
        
        # Use the first prompt from config
        prompt = EXPERIMENT_CONFIG["test_prompts"][0]
        
        print(f"\nPrompt: '{prompt}'")
        print("\nRunning baseline generation (no steering)...")
        
        # Run baseline test
        baselines = runner.run_baseline_tests([prompt])
        
        # Run a quick steering sweep on 'confusion' feature
        print("\nRunning steering test on 'confusion' feature...")
        steering_results = runner.run_steering_sweep(
            prompts=[prompt],
            features=["confusion"],
            strengths=[0, 5, 10]
        )
        
        print("\n" + "="*60)
        print("QUICK TEST COMPLETED SUCCESSFULLY")
        print("="*60)
        
    except Exception as e:
        print(f"\nError during quick test: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Run a quick smoke test")
    args = parser.parse_args()

    check_system()

    if args.quick:
        run_quick()
    else:
        print("Please run with --quick to test the setup.")