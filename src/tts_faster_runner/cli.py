import argparse
import contextlib
import signal
import socket
import threading
import time
import webbrowser

import uvicorn

from . import messages
from .api import admin_url, create_app
from .config import Settings
from .messages import Text, describe
from .service import Runner


def say(message):
    return messages.render(message, messages.default)


def bind(host, port):
    listener = socket.create_server((host, port))
    listener.setblocking(False)
    return listener


def _open_when_started(server, url):
    for _ in range(100):
        if server.started:
            webbrowser.open(url)
            return
        if server.should_exit:
            return
        time.sleep(0.1)


def _terminate(signum, frame):
    raise SystemExit(0)


@contextlib.contextmanager
def _stopping_on_sigterm():
    """Let SIGTERM (systemd, Docker) end the service the way Ctrl+C does. uvicorn stops serving and then passes the
    signal on; raising here runs the cleanup, instead of the process dying where it stands and leaving its
    subprocesses behind."""
    previous = signal.signal(signal.SIGTERM, _terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def serve(settings, open_browser):
    settings.prepare()
    with _stopping_on_sigterm(), contextlib.ExitStack() as listeners:
        # Take the ports before anything touches the data directory: a second start of the same service fails
        # here, before its startup cleanup could remove the running service's unsaved generations.
        admin_sockets = [listeners.enter_context(bind(host, settings.port)) for host in settings.hosts]
        api_sockets = [listeners.enter_context(bind(host, settings.api_port)) for host in settings.hosts]
        runner = Runner(settings)
        try:
            admin = uvicorn.Server(uvicorn.Config(create_app(runner, admin=True), port=settings.port))
            api = uvicorn.Server(uvicorn.Config(create_app(runner), port=settings.api_port))
            thread = threading.Thread(target=api.run, kwargs={"sockets": api_sockets}, name="api")
            for host in settings.hosts:
                print(say(Text("cli.admin", url=admin_url(settings, host))), flush=True)
            for host in settings.hosts:
                print(say(Text("cli.api", url=f"http://{host}:{settings.api_port}")), flush=True)
            print(say(Text("cli.data", path=str(settings.root))), flush=True)
            thread.start()
            if open_browser:
                threading.Thread(target=_open_when_started, args=(admin, admin_url(settings)), daemon=True).start()
            try:
                admin.run(sockets=admin_sockets)
            finally:
                api.should_exit = True
                thread.join()
        finally:
            runner.close()


def main():
    parser = argparse.ArgumentParser(prog="tts-faster-runner", description=say(Text("cli.description")))
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("serve", help=say(Text("cli.serve")))
    command.add_argument("--data-dir", help=say(Text("cli.dataDir")))
    command.add_argument("--port", type=int, help=say(Text("cli.port")))
    command.add_argument("--api-port", type=int, help=say(Text("cli.apiPort")))
    command.add_argument("--lan-host", help=say(Text("cli.lanHost")))
    command.add_argument("--open", action="store_true", help=say(Text("cli.open")))
    args = parser.parse_args()
    try:
        settings = Settings.read(args.data_dir, port=args.port, api_port=args.api_port, lan_host=args.lan_host)
        serve(settings, args.open)
    except KeyboardInterrupt:
        parser.exit(130)
    except (OSError, TypeError, ValueError) as exc:
        parser.exit(1, say(Text("cli.failed", detail=describe(exc))) + "\n")
