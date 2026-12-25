#!/usr/bin/env python3
"""
Local Device & User ID Execution Evidence Helper for Tripti Malla (STW7082CEM).
Run on Tripti's local machine after installing Python, Java 17, and PySpark to
record genuine local hostname, username, timestamp, and environment versions.
"""
import getpass, os, platform, socket, subprocess, sys
from datetime import datetime
from pathlib import Path

def main():
    out_path = Path(__file__).resolve().parent.parent / "results" / "local_device_evidence.txt"
    lines = [
        "======================================================================",
        "STW7082CEM LOCAL EXECUTION EVIDENCE - TRIPTI MALLA",
        "======================================================================",
        f"Timestamp : {datetime.now().isoformat(timespec='seconds')}",
        f"User ID   : {getpass.getuser()}",
        f"Hostname  : {socket.gethostname()}",
        f"OS        : {platform.platform()}",
        f"Python    : {sys.version.splitlines()[0]}",
    ]
    for label, cmd in [("Java", ["java", "-version"]), ("PySpark", [sys.executable, "-c", "import pyspark; print(pyspark.__version__)"])]:
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            ver = (res.stdout.strip() or res.stderr.strip()).splitlines()[0]
        except Exception as exc:
            ver = f"Not found ({exc})"
        lines.append(f"{label:<10}: {ver}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved local evidence to: {out_path}")

if __name__ == "__main__":
    main()
