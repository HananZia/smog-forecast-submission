"""Run this before opening the dashboard to fetch the latest data."""
import os, subprocess, sys

HERE = os.path.dirname(__file__)
for script, *args in (("download_openaq.py", "--update"), ("download_live.py",), ("download_weather.py",),
                      ("update_fires.py",), ("download_forecasts.py",), ("build_dataset.py",)):
    print("==", script, flush=True)
    subprocess.run([sys.executable, "-u", os.path.join(HERE, script), *args], check=True)
