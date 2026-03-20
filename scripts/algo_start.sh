#!/bin/bash

# Default port
PORT=${1:-4000}
APP_NAME="main"

echo "Starting Flask app '$APP_NAME' on port $PORT..."

/home/mdpgroup13/.local/bin/uv run flask --app main run --host 0.0.0.0 --port $PORT