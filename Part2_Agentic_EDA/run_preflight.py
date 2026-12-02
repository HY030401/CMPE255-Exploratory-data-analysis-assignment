"""Run the official Stage 2 Airbnb agents against the existing local model store."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import ProxyHandler, build_opener

import psutil


ROOT = Path(__file__).resolve().parent
MODEL = "qwen3:4b"
NO_WINDOW = subprocess.CREATE_NO_WINDOW


def local_json(port, route):
    opener = build_opener(ProxyHandler({}))
    with opener.open(f"http://127.0.0.1:{port}{route}", timeout=2) as response:
        return json.load(response)


def files_signature(root):
    return {str(path.relative_to(root)): (path.stat().st_size, path.stat().st_mtime_ns)
            for path in root.rglob("*") if path.is_file()}


def stop_owned(process):
    if process.poll() is None:
        children = psutil.Process(process.pid).children(recursive=True)
        process.terminate()
        process.wait(timeout=10)
        for child in children:
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        _, remaining = psutil.wait_procs(children, timeout=5)
        for child in remaining:
            child.kill()
        psutil.wait_procs(remaining, timeout=5)
        if any(child.is_running() for child in remaining):
            raise RuntimeError("An owned Ollama runner remained active after cleanup")


def run(args):
    if args.port != 11435 or args.context != 8192:
        raise ValueError("Stage 2 uses the verified loopback port 11435 and context 8192")
    executable = args.ollama.resolve(strict=True)
    models = args.models.resolve(strict=True)
    if any("genesis" in str(path).lower() for path in (executable, models)):
        raise ValueError("Genesis paths are excluded")
    expected = models / "manifests/registry.ollama.ai/library/qwen3/4b"
    if not expected.is_file():
        raise FileNotFoundError("The existing qwen3:4b manifest was not found")
    with socket.socket() as port_check:
        port_check.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        port_check.bind(("127.0.0.1", args.port))

    out = ROOT / "results" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True)
    summary = {"python": sys.version.split()[0], "model": MODEL, "port": args.port,
               "packages": {p: version(p) for p in [
                   "ai-data-science-team", "langchain-ollama", "langchain-core",
                   "langgraph", "ollama", "plotly", "pandas", "psutil"
               ]}, "trials": [], "peak_server_tree_rss_mib": 0}
    dependency_check = subprocess.run([sys.executable, "-m", "pip", "check"],
                                      capture_output=True, text=True, timeout=20)
    summary["pip_check"] = dependency_check.stdout.strip() or dependency_check.stderr.strip()
    before = files_signature(models)
    started = time.monotonic()
    with TemporaryDirectory(prefix="cmpe255-ollama-") as temporary:
        profile = Path(temporary)
        replacements = [(str(profile), "[TEMP_PROFILE]"), (str(ROOT), "[PART2]"),
                        (str(executable.parent.parent), "[COWORKERS_RUNTIME]"),
                        (str(Path.home()), "[USERPROFILE]")]

        def sanitize(text):
            for old, new in replacements:
                text = text.replace(old, new)
                text = text.replace(old.replace("\\", "\\\\"), new)
            return re.sub(r"(?m)^ssh-ed25519 [^\r\n]+", "[TEMP_PUBLIC_KEY]", text)

        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("OLLAMA_", "LANGCHAIN_", "LANGSMITH_", "OPENAI_"))}
        env.update(
            USERPROFILE=temporary, HOME=temporary, LOCALAPPDATA=str(profile / "Local"),
            APPDATA=str(profile / "Roaming"), TEMP=temporary, TMP=temporary,
            CMPE255_MODEL_ID=MODEL,
            CMPE255_MODEL_BASE_URL=f"http://127.0.0.1:{args.port}",
            OLLAMA_MODELS=str(models), OLLAMA_HOST=f"127.0.0.1:{args.port}",
            OLLAMA_NO_CLOUD="true", OLLAMA_NOHISTORY="true", OLLAMA_NOPRUNE="true",
            OLLAMA_NUM_PARALLEL="1", OLLAMA_MAX_LOADED_MODELS="1",
            OLLAMA_CONTEXT_LENGTH=str(args.context), CMPE255_CONTEXT=str(args.context),
            LANGSMITH_TRACING="false",
            PYTHONIOENCODING="utf-8", MPLBACKEND="Agg", MPLCONFIGDIR=str(profile / "matplotlib"),
            IPYTHONDIR=str(profile / "ipython"), NO_PROXY="127.0.0.1,localhost",
        )
        logfile = profile / "ollama.log"
        server = None
        try:
            dependency_check.check_returncode()
            with logfile.open("wb") as log:
                server = subprocess.Popen([str(executable), "serve"], cwd=profile, env=env,
                                          stdout=log, stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"Ollama exited during startup with code {server.returncode}")
                try:
                    listening = psutil.Process(server.pid).net_connections(kind="tcp")
                    if any(c.status == psutil.CONN_LISTEN and c.laddr.port == args.port for c in listening):
                        tags = local_json(args.port, "/api/tags")["models"]
                        break
                except (OSError, psutil.AccessDenied):
                    pass
                time.sleep(0.4)
            else:
                raise TimeoutError("Could not verify ownership and readiness of the Ollama listener")
            assert any(m["name"] == MODEL for m in tags), "Model absent; pulling is disabled"
            summary["server"] = local_json(args.port, "/api/version")

            name = "airbnb"
            dest = out / name
            dest.mkdir()
            start = time.monotonic()
            returncode = None
            error = None
            print(f"Starting {name}", flush=True)
            server_process = psutil.Process(server.pid)
            log_path = dest / "trial.log"
            with log_path.open("wb") as handle:
                command = [sys.executable, str(ROOT / "run_airbnb.py"), str(dest),
                           "--dataset", args.dataset]
                if args.charts_only:
                    command.append("--charts-only")
                limit = 1000
                worker = subprocess.Popen(command,
                                          cwd=profile, env=env, stdout=handle,
                                          stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
                try:
                    while worker.poll() is None:
                        if time.monotonic() - start > limit:
                            raise TimeoutError(f"Trial exceeded {limit} seconds")
                        group = [server_process, *server_process.children(recursive=True)]
                        rss = 0
                        for process in group:
                            try:
                                rss += process.memory_info().rss
                            except psutil.NoSuchProcess:
                                pass
                        summary["peak_server_tree_rss_mib"] = max(
                            summary["peak_server_tree_rss_mib"], round(rss / 2**20, 1))
                        time.sleep(0.25)
                    returncode = worker.returncode
                except TimeoutError as exc:
                    error = str(exc)
                    stop_owned(worker)
                finally:
                    if worker.poll() is None:
                        stop_owned(worker)
            contents = sanitize(log_path.read_text(encoding="utf-8", errors="replace"))
            log_path.write_text(contents, encoding="utf-8")
            for artifact in dest.glob("*.json"):
                text = artifact.read_text(encoding="utf-8")
                artifact.write_text(sanitize(text), encoding="utf-8")
            passed = returncode == 0
            error_lines = [line for line in contents.strip().splitlines()
                           if line and not line.startswith("During task with name ")]
            summary["trials"].append({
                "trial": name, "passed": passed,
                "seconds": round(time.monotonic() - start, 2),
                "error": error or (error_lines[-1] if not passed and error_lines else None),
                "artifacts": sorted(p.name for p in dest.iterdir()),
            })
            status = "completed; review chart evidence" if passed else "failed"
            print(f"{name}: {status}", flush=True)
            summary["loaded_model"] = local_json(args.port, "/api/ps").get("models", [])
        except Exception as exc:
            summary["run_error"] = sanitize(f"{type(exc).__name__}: {exc}")
        finally:
            try:
                if server is not None:
                    stop_owned(server)
                summary["server_stopped"] = server is None or server.poll() is not None
            finally:
                if logfile.exists():
                    (out / "ollama.log").write_text(
                        sanitize(logfile.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
                summary["model_files_unchanged"] = before == files_signature(models)
                summary["elapsed_seconds"] = round(time.monotonic() - started, 2)
                (out / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Results: {out.relative_to(ROOT)}", flush=True)
    return not summary.get("run_error") and len(summary["trials"]) == 1 and all(
        t["passed"] for t in summary["trials"]
    ) and summary["model_files_unchanged"] and summary["server_stopped"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ollama", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--port", type=int, default=11435)
    parser.add_argument("--context", type=int, choices=(8192,), default=8192)
    parser.add_argument("--dataset", default="../Part1_Traditional_Data_Science/AB_NYC_2019.csv",
                        help="CSV path relative to the Part 2 directory")
    parser.add_argument("--charts-only", action="store_true", help="Run only the two simplified Airbnb chart tasks")
    sys.exit(0 if run(parser.parse_args()) else 1)
