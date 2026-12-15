import json
import subprocess
import sys

def run_all(json_file):
    with open(json_file, "r") as f:
        jobs = json.load(f)
    
    total = len(jobs)
    for idx, jid in enumerate(jobs.keys(), 1):
        print(f"\n==========================================")
        print(f" Running [{idx}/{total}]: {jid}")
        print(f"==========================================")
        subprocess.run([sys.executable, "run_one.py", json_file, jid])

if __name__ == "__main__":
    target_json = sys.argv[1] if len(sys.argv) > 1 else "jobs_stage1.json"
    run_all(target_json)