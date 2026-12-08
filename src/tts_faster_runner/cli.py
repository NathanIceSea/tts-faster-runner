import argparse
import contextlib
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


def serve(settings, open_browser):
    settings.prepare()
    with contextlib.ExitStack() as listeners:
        # Take the ports before anything touches the data directory: a second start of the same service fails
        # here, before its startup cleanup could remove the running service's unsaved generations.
        local_socket = listeners.enter_context(bind("127.0.0.1", settings.port))
        lan_socket = listeners.enter_context(bind(settings.lan_host, settings.lan_port)) if settings.lan_host else None
        runner = Runner(settings)
        try:
            local = uvicorn.Server(uvicorn.Config(create_app(runner, admin=True),
                                                  host="127.0.0.1", port=settings.port))
            lan, thread = None, None
            if lan_socket:
                lan = uvicorn.Server(uvicorn.Config(create_app(runner),
                                                    host=settings.lan_host, port=settings.lan_port))
                thread = threading.Thread(target=lan.run, kwargs={"sockets": [lan_socket]}, name="lan-api")
            url = admin_url(settings)
            print(say(Text("cli.admin", url=url)), flush=True)
            print(say(Text("cli.data", path=str(settings.root))), flush=True)
            if thread:
                thread.start()
                print(say(Text("cli.lan", url=f"http://{settings.lan_host}:{settings.lan_port}")), flush=True)
            if open_browser:
                threading.Thread(target=_open_when_started, args=(local, url), daemon=True).start()
            try:
                local.run(sockets=[local_socket])
            finally:
                if thread:
                    lan.should_exit = True
                    thread.join()
        finally:
            runner.close()


def main():
    parser = argparse.ArgumentParser(prog="tts-faster-runner", description=say(Text("cli.description")))
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("serve", help=say(Text("cli.serve")))
    command.add_argument("--data-dir", help=say(Text("cli.dataDir")))
    command.add_argument("--port", type=int, help=say(Text("cli.port")))
    command.add_argument("--lan-host", help=say(Text("cli.lanHost")))
    command.add_argument("--lan-port", type=int, help=say(Text("cli.lanPort")))
    command.add_argument("--open", action="store_true", help=say(Text("cli.open")))
    args = parser.parse_args()
    try:
        settings = Settings.read(args.data_dir, port=args.port, lan_host=args.lan_host, lan_port=args.lan_port)
        serve(settings, args.open)
    except (OSError, TypeError, ValueError) as exc:
        parser.exit(1, say(Text("cli.failed", detail=describe(exc))) + "\n")
