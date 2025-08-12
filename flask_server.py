

from flask import Flask, jsonify, request
from collections import deque
# helper script to generate synthetic data (simulating sensor readings)
from generator import start_data_generator

app = Flask(__name__)

# Simulated in-memory data store
sensor_data = deque(maxlen=1000)  # elements will be populated by generator
DEFAULT_N = 50  # default number of readings to return


@app.route("/health")
def health():
    """ Health check endpoint to verify server is running. """
    return jsonify({"status": "ok", "count": len(sensor_data)})


@app.route('/data')
def get_data():
    """ Endpoint to retrieve the most recent sensor readings. """
    try:
        n = int(request.args.get('n', DEFAULT_N))   # number of recent readings (default: 50)
        n = max(1, min(n, len(sensor_data)))        # limit to 1-1000
    except ValueError:
        n = min(DEFAULT_N, len(sensor_data))        # fallback to default n if invalid
    return jsonify(list(sensor_data)[-n:])


if __name__ == '__main__':
    # spawn generator thread to populate sensor_data before starting the server
    start_data_generator(sensor_data, interval_s=1.0)
    app.run(debug=True)