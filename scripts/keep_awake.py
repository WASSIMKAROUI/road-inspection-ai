"""Keep Windows from idle-sleeping while a long job runs (no settings changed).

Usage: python scripts/keep_awake.py <file-to-watch> <text-that-means-done>
Holds the system awake until the watched file contains the text.
"""
import ctypes
import sys
import time
from pathlib import Path

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001

if __name__ == "__main__":
    watch, done_text = Path(sys.argv[1]), sys.argv[2]
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    try:
        while not (watch.exists() and done_text in watch.read_text(errors="ignore")):
            time.sleep(30)
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
