#!/usr/bin/env python3
"""
Simple wrapper to run the Chainlit app with the correct environment and paths.
"""
import subprocess
import sys
import os

def main():
    # project_root is the directory where this script resides
    project_root = os.path.dirname(os.path.abspath(__file__))
    app_path = os.path.join(project_root, "src", "app.py")
    
    if not os.path.exists(app_path):
        print(f"Error: Could not find app.py at {app_path}")
        sys.exit(1)
    
    # Construct the command
    chainlit_cmd = [
        sys.executable,  # Use current Python interpreter
        "-m", "chainlit", "run",
        app_path,
        "--port=8000"
    ]
    
    # Add project root to PYTHONPATH to ensure 'config' and 'src' are importable
    env = os.environ.copy()
    env["PYTHONPATH"] = project_root + os.pathsep + env.get("PYTHONPATH", "")
    
    print(f"Starting Maritime AI Assistant on http://localhost:8000")
    try:
        subprocess.run(chainlit_cmd, env=env)
    except KeyboardInterrupt:
        print("\nStopping assistant...")

if __name__ == "__main__":
    main()
