#!/usr/bin/env python
import sys
print("START", flush=True)
sys.stdout.flush()

try:
    print("Importing config...", flush=True)
    sys.stdout.flush()
    from config import MODEL_CONFIG
    print(f"Config imported: model={MODEL_CONFIG.get('model_name')}", flush=True)
    sys.stdout.flush()
except Exception as e:
    print(f"ERROR importing config: {e}", flush=True)
    sys.stdout.flush()
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("Done", flush=True)
