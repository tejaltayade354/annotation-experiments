import os
import sys
import argparse
import logging
import json

# Ensure current script directory is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from label_studio_ml.api import init_app
from model import YOLO11Model

_DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")


def get_kwargs_from_config(config_path=_DEFAULT_CONFIG_PATH):
    if not os.path.exists(config_path):
        return dict()
    with open(config_path) as f:
        config = json.load(f)
    assert isinstance(config, dict)
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Label Studio YOLO11 ML Backend")
    parser.add_argument(
        "-p", "--port", dest="port", type=int, default=9090,
        help="Server port (default: 9090)"
    )
    parser.add_argument(
        "--host", dest="host", type=str, default="0.0.0.0",
        help="Server host (default: 0.0.0.0)"
    )
    parser.add_argument(
        "-d", "--debug", dest="debug", action="store_true",
        help="Switch debug mode"
    )
    parser.add_argument(
        "--log-level", dest="log_level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO",
        help="Logging level"
    )
    parser.add_argument(
        "--model-dir", dest="model_dir", default=os.path.dirname(__file__),
        help="Directory where models are stored"
    )
    parser.add_argument(
        "--check", dest="check", action="store_true",
        help="Validate model instance before launching server"
    )

    args = parser.parse_args()

    if args.log_level:
        logging.root.setLevel(args.log_level)

    kwargs = get_kwargs_from_config()

    if args.check:
        print('Validating YOLO11Model instance creation...')
        model = YOLO11Model(**kwargs)
        print('Model check passed successfully!')

    app = init_app(
        model_class=YOLO11Model,
        model_dir=os.environ.get("MODEL_DIR", args.model_dir),
        redis_queue=os.environ.get("RQ_QUEUE_NAME", "default"),
        redis_host=os.environ.get("REDIS_HOST", "localhost"),
        redis_port=os.environ.get("REDIS_PORT", 6379),
        **kwargs
    )

    print(f"Starting YOLO11 Label Studio ML Backend on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug)
else:
    app = init_app(
        model_class=YOLO11Model,
        model_dir=os.environ.get("MODEL_DIR", os.path.dirname(__file__)),
        redis_queue=os.environ.get("RQ_QUEUE_NAME", "default"),
        redis_host=os.environ.get("REDIS_HOST", "localhost"),
        redis_port=os.environ.get("REDIS_PORT", 6379)
    )
