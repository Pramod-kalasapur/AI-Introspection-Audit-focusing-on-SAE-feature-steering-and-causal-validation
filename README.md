# Real-Time Introspection Audit

A framework for distinguishing linguistic mimicry from causally grounded 
self-reports in large language models.

## Overview

This project uses **Activation Steering** with **Sparse Autoencoders** to 
test whether AI self-reports are mechanistically grounded in internal states.

### Key Question
> When an AI says "I'm confused," is that report **caused** by actual 
> internal confusion, or is it just statistical mimicry?

## Quick Start

```bash
# 1. Clone and enter project
cd introspection_audit

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up Hugging Face token
# Edit .env file with your token

# 5. Run quick test
python main.py --quick

# 6. Run full experiment
python main.py
```

## Project Structure
