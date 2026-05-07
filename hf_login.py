import os
import sys

from huggingface_hub import login


token = os.environ.get("HF_TOKEN")
if not token:
    sys.exit("Set HF_TOKEN in your environment before running this script.")

login(token=token, add_to_git_credential=True)
print("Login successful!")
