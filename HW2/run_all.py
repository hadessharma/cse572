"""Run all computational tasks (prints summaries; writes figures under output/)."""
import subprocess
import sys

mods = [
    "src.task1_titanic",
]

if __name__ == "__main__":
    for m in mods:
        print("\n" + "=" * 60 + "\n" + m + "\n" + "=" * 60)
        r = subprocess.run([sys.executable, "-m", m], cwd=__import__("pathlib").Path(__file__).parent)
        if r.returncode != 0:
            sys.exit(r.returncode)
    print("\nDone. See output/ for PNGs and task1_results.json.")
