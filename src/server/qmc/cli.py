"""`qmc serve`."""

from __future__ import annotations

import argparse
import logging
import os
import sys

from qmc import access
from qmc import settings as settings_module
from qmc.logs import SERVER_LOGGER

logger = logging.getLogger(f"{SERVER_LOGGER}.cli")


def _original_argv() -> list[str]:
    """The command that started this process, for a re-exec that must behave identically."""
    return [sys.executable, *sys.orig_argv[1:]] if hasattr(sys, "orig_argv") else [sys.executable, *sys.argv]


def serve() -> int:
    import uvicorn

    from qmc.app import create_app
    from qmc.downloads import Downloads
    from qmc.logbuffer import LogBuffer, attach
    from qmc.logs import capture_loguru, setup_logging
    from qmc.session import discard_local_token, issue_local_token

    try:
        settings = settings_module.load_settings()
    except settings_module.ConfigError as exc:
        # The configuration is the one thing the dashboard could repair, and the dashboard needs a server. Starting on
        # the defaults (and saying so) keeps the repair screen reachable.
        print(f"qmc: {exc}\nqmc: starting with the default settings", file=sys.stderr)
        settings = settings_module.Settings()
    settings_module.activate(settings)
    # ACE-Step keeps a `.cache/` in the working directory; the data directory is the one place that is ours.
    os.chdir(settings_module.home())

    # A file of its own only when asked for: under the menubar app the output is already captured in `server.log`.
    log_file = os.environ.get("QMC_LOG_FILE") or None
    setup_logging(settings.server.log_level, log_file=log_file)
    log_buffer = LogBuffer()
    attach(log_buffer)
    capture_loguru()

    restart_wanted = False

    def request_restart() -> None:
        nonlocal restart_wanted
        restart_wanted = True
        server.should_exit = True

    # Issued on every start: it is the credential of last resort, and the one the menubar app and the CLI present.
    local_token = issue_local_token()
    downloads = Downloads()
    app = create_app(
        settings, local_token=local_token, request_restart=request_restart, log_buffer=log_buffer, downloads=downloads
    )
    host = access.effective_host(settings)
    for issue in access.issues(settings):
        logger.warning("%s", issue.message)
    if host != settings.server.host:
        logger.warning("Listening on %s only, not on %s: see above.", host, settings.server.host)
    server = uvicorn.Server(
        uvicorn.Config(app, host=host, port=settings.server.port, log_level="warning", access_log=False,
                       timeout_graceful_shutdown=5)
    )
    logger.info("Quantum Music Composer listening on http://%s:%d", host, settings.server.port)
    server.run()
    downloads.stop()
    # A token file that outlives its server is a credential for a process that no longer exists. Not before a re-exec:
    # the replacement issues its own.
    if not restart_wanted:
        discard_local_token()
    if restart_wanted:
        logger.info("Restarting: re-executing %s", " ".join(_original_argv()))
        sys.stdout.flush()
        sys.stderr.flush()
        os.execv(sys.executable, _original_argv())
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="qmc", description="Quantum Music Composer")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("serve", help="run the composer")
    fetch = sub.add_parser("fetch", help="download one model (what the menubar app and the dashboard run)")
    fetch.add_argument("engine")
    fetch.add_argument("model")
    args = parser.parse_args()
    if args.command == "fetch":
        from qmc import fetch as fetch_module

        raise SystemExit(fetch_module.main([args.engine, args.model]))
    raise SystemExit(serve())
