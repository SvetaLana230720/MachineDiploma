import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

try:
    import dotenv  # type: ignore
except ImportError:  # pragma: no cover
    dotenv = None


ROOT = Path(__file__).resolve().parent


def python_bin() -> str:
    venv_python = ROOT / ".venv" / "bin" / "python"
    if venv_python.exists():
        return str(venv_python)
    return sys.executable


def spawn(name: str, cmd: List[str], env: Optional[Dict[str, str]] = None) -> subprocess.Popen:
    print(f"[launcher] starting {name}: {' '.join(cmd)}", flush=True)
    return subprocess.Popen(cmd, cwd=ROOT, env=env)


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified launcher for gateway, bot, and edge agent.")
    parser.add_argument(
        "service",
        choices=["gateway", "bot", "agent", "all"],
        help="What to run.",
    )
    parser.add_argument("--gateway-host", default="0.0.0.0", help="Gateway bind host.")
    parser.add_argument("--gateway-port", default="8000", help="Gateway bind port.")
    parser.add_argument("--bot-token", default=os.getenv("TELEGRAM_BOT_TOKEN"), help="Telegram bot token.")
    parser.add_argument(
        "--agent-config",
        default=str(ROOT / "edge" / "config.yaml"),
        help="Path to agent config (for agent service).",
    )
    parser.add_argument(
        "--pair-code",
        dest="pair_code",
        default=None,
        help="Override pair code for agent (passed through to agent).",
    )
    parser.add_argument(
        "--gateway-url",
        dest="gateway_url_override",
        default=None,
        help="Override gateway URL for bot/agent (and write into agent config).",
    )
    args = parser.parse_args()

    # Load env vars from .env if present.
    env_file = ROOT / ".env"
    if env_file.exists() and dotenv:
        dotenv.load_dotenv(env_file)

    procs: List[subprocess.Popen] = []
    gateway_url = args.gateway_url_override or f"http://localhost:{args.gateway_port}"
    py = python_bin()
    if py != sys.executable:
        print(f"[launcher] using interpreter {py}", flush=True)

    try:
        if args.service in ("gateway", "all"):
            cmd = [
                py,
                "-m",
                "uvicorn",
                "gateway.main:app",
                "--host",
                args.gateway_host,
                "--port",
                str(args.gateway_port),
            ]
            procs.append(spawn("gateway", cmd))

        if args.service in ("bot", "all"):
            token = args.bot_token or os.getenv("TELEGRAM_BOT_TOKEN")
            if not token:
                print("TELEGRAM_BOT_TOKEN is required for bot", file=sys.stderr)
                return 1
            env = os.environ.copy()
            env["TELEGRAM_BOT_TOKEN"] = token
            env.setdefault("GATEWAY_URL", gateway_url)
            cmd = [py, str(ROOT / "bot" / "bot.py")]
            procs.append(spawn("bot", cmd, env=env))

        if args.service in ("agent", "all"):
            cfg_path = Path(args.agent_config)
            if not cfg_path.exists():
                print(f"Agent config not found: {cfg_path}", file=sys.stderr)
                return 1
            env = os.environ.copy()
            env.setdefault("GATEWAY_URL", gateway_url)
            cmd = [py, str(ROOT / "edge" / "agent.py"), "--config", str(cfg_path)]
            if args.gateway_url_override:
                cmd.extend(["--gateway-url", args.gateway_url_override])
            if args.pair_code:
                cmd.extend(["--pair-code", args.pair_code])
            procs.append(spawn("agent", cmd, env=env))

        if not procs:
            print("Nothing to run", file=sys.stderr)
            return 1

        print("[launcher] running. Ctrl+C to stop.", flush=True)
        while True:
            time.sleep(1)
            for p in procs:
                if p.poll() is not None:
                    print(f"[launcher] process exited with code {p.returncode}", flush=True)
                    return p.returncode or 0
    except KeyboardInterrupt:
        print("\n[launcher] stopping...", flush=True)
        return 0
    finally:
        for p in procs:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        print("[launcher] all processes stopped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
