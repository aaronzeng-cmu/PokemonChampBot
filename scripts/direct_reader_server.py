"""Start the already uploaded localhost-only observer with a bounded ADB wait.

LDPlayer's su can retain ADB's pipe after frida-server has daemonized. A bounded
host wait followed by an exact PID check handles that without restarting ADB.
"""
import argparse
import json
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", required=True)
    parser.add_argument("--serial", required=True)
    args = parser.parse_args()
    name = "pokemonchampbot-frida-server-17.17.0"
    command = (f"su -c '/data/local/tmp/{name} --listen 127.0.0.1:27042 --daemonize "
               "> /data/local/tmp/pokemonchampbot-frida-server.log 2>&1 < /dev/null'")
    base = [args.adb, "-s", args.serial, "shell"]
    timed_out = False
    try:
        started = subprocess.run(base + [command], capture_output=True, text=True, timeout=5)
        if started.returncode:
            raise RuntimeError(started.stderr.strip() or started.stdout.strip())
    except subprocess.TimeoutExpired:
        timed_out = True
    process = subprocess.run(base + ["pidof", name], capture_output=True, text=True, timeout=5)
    pid = process.stdout.strip()
    if process.returncode or not pid.isdigit():
        raise RuntimeError("Observer did not start with one identifiable PID")
    print(json.dumps({"pid": int(pid), "adb_pipe_timeout": timed_out}))


if __name__ == "__main__":
    main()
