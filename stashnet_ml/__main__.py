"""stashnet-ml command line: serve the models, or only download them."""

import argparse
import logging
import os
import threading

from . import __version__
from .engine import Engine
from .models import ModelFiles, Sessions, default_models_dir
from .providers import MIGRAPHX, pick_providers
from .server import Server

log = logging.getLogger("stashnet_ml")


def download_in_background(files):
    try:
        files.ensure_all()
    except Exception as e:
        log.warning("Couldn't download the models now (%s); the first request will try again", e)


def prepare_in_background(files, sessions):
    """Downloads the models, then on MIGraphX compiles them before the first request needs them."""
    download_in_background(files)
    if MIGRAPHX in sessions.providers:
        try:
            sessions.warm_up()
        except Exception:
            log.exception("Couldn't prepare the models on the GPU; each compiles on its first request instead")


def model_ttl(value):
    if value is None:
        value = float(os.environ.get("STASHNET_ML_MODEL_TTL") or os.environ.get("MACHINE_LEARNING_MODEL_TTL") or 300)
    return max(0.0, value)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="stashnet-ml", description="ML server for StashNet (Immich ML API).")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="address to listen on (0.0.0.0 for other machines or containers; default 127.0.0.1)",
    )
    parser.add_argument("--port", type=int, default=3003, help="port (default 3003, as Immich ML)")
    parser.add_argument(
        "--models-dir",
        default=None,
        help=f"model folder (default {default_models_dir()}); an Immich ML cache folder works too",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "gpu", "cpu"],
        default=None,
        help="auto (default, or STASHNET_ML_DEVICE): a GPU when onnxruntime has one",
    )
    parser.add_argument(
        "--model-ttl",
        type=float,
        default=None,
        help="unload a model after this many seconds without a call; 0 keeps them loaded "
        "(default 300, or STASHNET_ML_MODEL_TTL, as Immich ML's MACHINE_LEARNING_MODEL_TTL)",
    )
    parser.add_argument("--download", action="store_true", help="download the models, the optional ones too, and exit")
    parser.add_argument("--verify", action="store_true", help="check the model files' SHA-256 and exit")
    parser.add_argument("--verbose", action="store_true", help="log every request")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    logging.getLogger("PIL").setLevel(logging.INFO)  # its debug lines are per picture chunk
    files = ModelFiles(args.models_dir or default_models_dir())
    if args.download:
        files.ensure_all(optional=True)
        log.info("Models are in %s", files.root)
        return
    if args.verify:
        bad = files.verify()
        for name in bad:
            log.error("Missing or changed: %s", name)
        log.info(
            "All model files match their pinned SHA-256"
            if not bad
            else "Run with --download to fetch them again (delete the changed files first)"
        )
        raise SystemExit(1 if bad else 0)

    providers = pick_providers(args.device)
    log.info("stashnet-ml %s, models in %s, providers %s", __version__, files.root, ", ".join(providers))
    sessions = Sessions(files, providers, model_ttl(args.model_ttl))
    threading.Thread(target=prepare_in_background, args=(files, sessions), name="prepare", daemon=True).start()
    server = Server((args.host, args.port), Engine(sessions))
    log.info("Listening on %s port %d", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
