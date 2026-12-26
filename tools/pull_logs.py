"""Pull the live bot's logs from the server for local analysis (read-only there).

    python tools/pull_logs.py              # pull now
    python tools/pull_logs.py --install    # schedule it every 2 weeks (Windows Task Scheduler)
    python tools/pull_logs.py --uninstall  # remove the schedule

Each pull goes to data/server_pull/YYYY-MM-DD/, and data/server_pull/latest/
always holds the newest good copy. History is in data/server_pull/pull.log.

Checks before a pull is accepted: every file arrives whole (ends in a newline)
and each append-only CSV still begins with the previous pull's exact contents.
A failed check leaves the previous copies alone and exits 1.

Server details are in data/server_pull/config.json (gitignored, this repo is
public): {"host": "user@address", "key": "~/.ssh/...", "bot_dir": "/path"}
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PULL_DIR = ROOT / "data" / "server_pull"
CONFIG = PULL_DIR / "config.json"
LATEST = PULL_DIR / "latest"
CSVS = ("nowcast_log.csv", "market_log.csv", "prediction_tape.csv", "shadow_log.csv")
# prediction_tape.csv has settled results filled in later, so it is not append-only.
APPEND_ONLY = ("nowcast_log.csv", "market_log.csv", "shadow_log.csv")
TASK = "KNYC pull server logs"
EVERY_WEEKS = 2
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

log = logging.getLogger("pull_logs")


def ssh_exe() -> str:
    for c in (shutil.which("ssh"), r"C:\Program Files\Git\usr\bin\ssh.exe",
              r"C:\Windows\System32\OpenSSH\ssh.exe"):
        if c and Path(c).exists():
            return c
    raise RuntimeError("ssh not found")


def remote(cfg: dict, command: str) -> bytes:
    r = subprocess.run([ssh_exe(), "-i", os.path.expanduser(cfg["key"]), "-o", "BatchMode=yes",
                        "-o", "ConnectTimeout=20", cfg["host"], command],
                       capture_output=True, stdin=subprocess.DEVNULL, timeout=300, creationflags=NO_WINDOW)
    if r.returncode:
        raise RuntimeError(f"ssh exit {r.returncode}: {r.stderr.decode(errors='replace').strip()[-300:]}")
    return r.stdout


def problem(name: str, new: bytes, old: bytes | None) -> str | None:
    """Why this copy must not be accepted, or None."""
    if not new.endswith(b"\n"):
        return "incomplete last line"
    if old and name in APPEND_ONLY and not new.startswith(old):
        return "does not continue the previous pull (rewritten or truncated on the server?)"
    return None


def fetch(cfg: dict, name: str) -> bytes:
    old = (LATEST / name).read_bytes() if (LATEST / name).exists() else None
    for attempt in range(3):          # the bot may be mid-write
        data = remote(cfg, f"cat '{cfg['bot_dir']}/logs/{name}'")
        why = problem(name, data, old)
        if why is None:
            return data
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{name}: {why}")


def pull(cfg: dict) -> Path:
    files = {n: fetch(cfg, n) for n in CSVS}
    files["bot_state.json"] = remote(cfg, f"cat '{cfg['bot_dir']}/logs/bot_state.json'")
    since = date.today() - timedelta(weeks=EVERY_WEEKS, days=2)
    files["journal.log"] = remote(cfg, f"journalctl -u knyc-bot --since {since} --no-pager")

    dest = PULL_DIR / date.today().isoformat()
    for folder in (dest, LATEST):     # nothing is written until every file passed
        folder.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            fd, tmp = tempfile.mkstemp(dir=folder)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, folder / name)
    last = files["nowcast_log.csv"].rstrip().rsplit(b"\n", 1)[-1]
    log.info("pulled to %s: %s", dest.name,
             ", ".join(f"{n} {d.count(b'\n') - 1:,} rows" for n, d in files.items() if n in CSVS))
    head = files["nowcast_log.csv"].split(b"\n", 1)[0].decode().strip().split(",")
    newest = datetime.fromisoformat(last.decode().split(",")[head.index("valid_t")])
    age = datetime.now(newest.tzinfo) - newest
    if age > timedelta(hours=3):
        log.warning("newest prediction is %.0f h old - the bot may be down", age.total_seconds() / 3600)
    return dest


def powershell(script: str) -> None:
    subprocess.run(["powershell", "-NoProfile", "-Command", "$ErrorActionPreference='Stop'; " + script], check=True)


def install() -> None:
    exe = Path(sys.executable).with_name("pythonw.exe")   # no console window
    q = lambda s: str(s).replace("'", "''")               # noqa: E731
    powershell(
        f"$a = New-ScheduledTaskAction -Execute '{q(exe)}' -Argument '\"{q(Path(__file__).resolve())}\"' "
        f"-WorkingDirectory '{q(ROOT)}'; "
        f"$t = New-ScheduledTaskTrigger -Weekly -WeeksInterval {EVERY_WEEKS} -DaysOfWeek Friday -At 8pm; "
        "$s = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries "
        "-DontStopIfGoingOnBatteries -RunOnlyIfNetworkAvailable -RestartCount 3 "
        "-RestartInterval (New-TimeSpan -Minutes 30) -ExecutionTimeLimit (New-TimeSpan -Minutes 20); "
        f"Register-ScheduledTask -TaskName '{TASK}' -Action $a -Trigger $t -Settings $s "
        "-Description 'Copies the KNYC bot logs into data/server_pull' -Force | Out-Null")
    print(f"scheduled: '{TASK}', every {EVERY_WEEKS} weeks, Friday 8 PM")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--uninstall", action="store_true")
    a = ap.parse_args()
    if a.install:
        install()
        return 0
    if a.uninstall:
        powershell(f"Unregister-ScheduledTask -TaskName '{TASK}' -Confirm:$false")
        return 0
    PULL_DIR.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.FileHandler(PULL_DIR / "pull.log", encoding="utf-8")]
    if sys.stderr is not None:        # None under pythonw
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", handlers=handlers)
    try:
        pull(json.loads(CONFIG.read_text()))
        return 0
    except Exception as exc:  # noqa: BLE001 - logged; Task Scheduler sees exit 1
        log.error("pull failed, previous copies untouched: %s: %s", type(exc).__name__, exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
