import argparse
import contextlib
import socket
import threading
import time
import webbrowser

import uvicorn

from .api import create_app
from .config import Settings
from .service import Runner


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
    runner = Runner(settings)
    try:
        with contextlib.ExitStack() as listeners:
            local_socket = listeners.enter_context(bind("127.0.0.1", settings.port))
            local = uvicorn.Server(uvicorn.Config(create_app(runner, admin=True),
                                                  host="127.0.0.1", port=settings.port))
            lan, thread = None, None
            if settings.lan_host:
                lan_socket = listeners.enter_context(bind(settings.lan_host, settings.lan_port))
                lan = uvicorn.Server(uvicorn.Config(create_app(runner),
                                                    host=settings.lan_host, port=settings.lan_port))
                thread = threading.Thread(target=lan.run, kwargs={"sockets": [lan_socket]}, name="lan-api")
            url = f"http://127.0.0.1:{settings.port}"
            print(f"管理页面 {url}", flush=True)
            print(f"数据目录 {settings.root}", flush=True)
            if thread:
                thread.start()
                print(f"局域网 API http://{settings.lan_host}:{settings.lan_port}", flush=True)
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
    parser = argparse.ArgumentParser(prog="tts-faster-runner", description="本地语音合成服务")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("serve", help="启动管理页面和 TTS API")
    command.add_argument("--data-dir", help="数据目录")
    command.add_argument("--port", type=int, help="管理端口")
    command.add_argument("--lan-host", help="允许手机接入的电脑 IPv4 地址")
    command.add_argument("--lan-port", type=int, help="局域网 API 端口")
    command.add_argument("--open", action="store_true", help="启动后打开浏览器")
    args = parser.parse_args()
    try:
        settings = Settings.read(args.data_dir, port=args.port, lan_host=args.lan_host, lan_port=args.lan_port)
        serve(settings, args.open)
    except (OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"启动失败。{exc}\n")
