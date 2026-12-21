"""
Launch training jobs inside tmux sessions so they survive SSH disconnection.

Usage:
  python launch.py roberta-base                    # start training in background
  python launch.py distilbert                      # shorthand names work too
  python launch.py --queue roberta bert distilbert # run models one after another
  python launch.py --list                          # show active sessions + recent log output
  python launch.py --attach roberta-base           # attach to a running session
  python launch.py --log roberta-base              # tail the log live (Ctrl-C to exit)
"""

import argparse
import os
import subprocess
import sys

from config import MODEL_ALIASES


def resolve_model(name: str) -> str:
    """Resolve shorthand alias to full HuggingFace model name."""
    return MODEL_ALIASES.get(name, name)


def session_name(short_name: str) -> str:
    return f"train-{short_name}"


def session_exists(name: str) -> bool:
    result = subprocess.run(
        ["tmux", "has-session", "-t", name],
        capture_output=True,
    )
    return result.returncode == 0


def short_name_from(model_name: str) -> str:
    return model_name.split("/")[-1]


def launch(model_arg: str):
    full_model = resolve_model(model_arg)
    sname = short_name_from(full_model)
    sess = session_name(sname)
    log_path = os.path.join("logs", f"{sname}.log")

    if session_exists(sess):
        print(f"Session '{sess}' is already running.")
        print(f"  Attach : tmux attach -t {sess}")
        print(f"  Log    : tail -f {log_path}")
        sys.exit(1)

    os.makedirs("logs", exist_ok=True)

    # Build the shell command that runs inside tmux
    venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venv", "bin", "python")
    cmd = (
        f"{venv_python} train.py --model {full_model} 2>&1 | tee {log_path}"
        f"; echo '\\n[Session ended. Press Enter to close.]'; read"
    )

    subprocess.run(
        ["tmux", "new-session", "-d", "-s", sess, "-c", os.path.dirname(os.path.abspath(__file__)), cmd],
        check=True,
    )

    print(f"Training started : {full_model}")
    print(f"Session          : {sess}")
    print(f"Log file         : {log_path}")
    print(f"")
    print(f"  Attach : tmux attach -t {sess}")
    print(f"  Log    : python launch.py --log {model_arg}")
    print(f"  Status : python launch.py --list")


def queue(model_args: list[str]):
    sess = "train-queue"

    if session_exists(sess):
        print(f"A queue session is already running.")
        print(f"  Attach : tmux attach -t {sess}")
        sys.exit(1)

    os.makedirs("logs", exist_ok=True)

    venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venv", "bin", "python")

    steps = []
    for arg in model_args:
        full_model = resolve_model(arg)
        sname = short_name_from(full_model)
        log_path = os.path.join("logs", f"{sname}.log")
        steps.append(f"{venv_python} train.py --model {full_model} 2>&1 | tee {log_path}")

    cmd = " && ".join(steps) + "; echo '\\n[Queue finished. Press Enter to close.]'; read"

    subprocess.run(
        ["tmux", "new-session", "-d", "-s", sess, "-c", os.path.dirname(os.path.abspath(__file__)), cmd],
        check=True,
    )

    print(f"Queue started — {len(model_args)} model(s) will run in order:")
    for i, arg in enumerate(model_args, 1):
        full_model = resolve_model(arg)
        sname = short_name_from(full_model)
        print(f"  {i}. {full_model}  →  logs/{sname}.log")
    print()
    print(f"  Attach : tmux attach -t {sess}")
    print(f"  Status : python launch.py --list")


def list_sessions():
    result = subprocess.run(
        ["tmux", "list-sessions", "-F", "#{session_name}"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print("No active tmux sessions.")
        return

    sessions = [s for s in result.stdout.strip().splitlines() if s.startswith("train-")]
    if not sessions:
        print("No active training sessions.")
        return

    for sess in sessions:
        sname = sess.removeprefix("train-")
        log_path = os.path.join("logs", f"{sname}.log")
        print(f"  {sess}")
        if os.path.exists(log_path):
            result = subprocess.run(["tail", "-n", "3", log_path], capture_output=True, text=True)
            for line in result.stdout.strip().splitlines():
                print(f"    {line}")
        print()


def attach(model_arg: str):
    full_model = resolve_model(model_arg)
    sname = short_name_from(full_model)
    sess = session_name(sname)

    if not session_exists(sess):
        print(f"No session '{sess}' found. Is training running?")
        print(f"  Start : python launch.py {model_arg}")
        sys.exit(1)

    os.execvp("tmux", ["tmux", "attach", "-t", sess])


def tail_log(model_arg: str):
    full_model = resolve_model(model_arg)
    sname = short_name_from(full_model)
    log_path = os.path.join("logs", f"{sname}.log")

    if not os.path.exists(log_path):
        print(f"Log not found: {log_path}")
        sys.exit(1)

    os.execvp("tail", ["tail", "-f", log_path])


def main():
    parser = argparse.ArgumentParser(
        description="Launch training in a tmux session (survives SSH disconnect)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("model", nargs="?", help="Model name or alias (e.g. roberta-base, distilbert)")
    parser.add_argument("--queue", nargs="+", metavar="MODEL", help="Run multiple models one after another")
    parser.add_argument("--list", action="store_true", help="List active training sessions")
    parser.add_argument("--attach", metavar="MODEL", help="Attach to a running session")
    parser.add_argument("--log", metavar="MODEL", help="Tail the log for a model")

    args = parser.parse_args()

    if args.queue:
        queue(args.queue)
    elif args.list:
        list_sessions()
    elif args.attach:
        attach(args.attach)
    elif args.log:
        tail_log(args.log)
    elif args.model:
        launch(args.model)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
