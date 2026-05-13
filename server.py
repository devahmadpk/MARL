from flask import Flask, jsonify, request
from flask_cors import CORS
from coordinator import Coordinator
import threading
import time
import json

"""Flask app that serves dashboard pages and streams live swarm state from background simulators."""

app = Flask(__name__, static_folder='dashboard', static_url_path='')
CORS(app)

# Two separate coordinators
coord_trained   = Coordinator(load_weights=True)
coord_untrained = Coordinator(load_weights=False)

# Shared state
latest_single  = {}
latest_dual    = {}
lock = threading.Lock()

def simulation_loop():
    global latest_single, latest_dual
    while True:
        p_trained   = coord_trained.tick()
        p_untrained = coord_untrained.tick()
        with lock:
            # Single view is intentionally the trained coordinator for the tactical map.
            latest_single = p_trained  # tactical map uses trained
            latest_dual   = {
                'trained':   p_trained,
                'untrained': p_untrained,
            }
        time.sleep(0.1)

threading.Thread(target=simulation_loop, daemon=True).start()

# ── Pages ────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return app.send_static_file('index.html')

@app.route('/training')
def training_page():
    return app.send_static_file('training.html')

@app.route('/evaluation')
def evaluation_page():
    return app.send_static_file('evaluation.html')

@app.route('/compare')
def compare_page():
    return app.send_static_file('compare.html')

# ── Data endpoints ───────────────────────────────────────────────────

@app.route('/state')
def state():
    with lock:
        return jsonify(latest_single)

@app.route('/dual_state')
def dual_state():
    with lock:
        return jsonify(latest_dual)

@app.route('/training_history')
def training_history():
    try:
        with open('training_history.json', 'r') as f:
            return jsonify(json.load(f))
    except FileNotFoundError:
        return jsonify({
            'episode_rewards': [],
            'losses':          [],
            'cohesion':        [],
            'detection_rate':  [],
            'epsilon':         [],
        })

@app.route('/eval_results')
def eval_results():
    try:
        with open('eval_results.json', 'r') as f:
            return jsonify(json.load(f))
    except FileNotFoundError:
        return jsonify({})

# ── Commands (go to trained coordinator = tactical map) ──────────────

@app.route('/command', methods=['POST'])
def command():
    data = request.json
    cmd  = data.get('cmd')

    if cmd == 'set_mode':
        coord_trained.set_mode(data['mode'])
    elif cmd == 'set_target':
        coord_trained.set_target(data['x'], data['y'])
    elif cmd == 'add_drone':
        coord_trained.add_drone(data.get('role', 'child'))
        coord_untrained.add_drone(data.get('role', 'child'))
    elif cmd == 'add_rogue':
        coord_trained.add_rogue()
        coord_untrained.add_rogue()
    elif cmd == 'toggle_dropout':
        coord_trained.toggle_dropout(int(data['drone_id']))
        coord_untrained.toggle_dropout(int(data['drone_id']))
    elif cmd == 'send_message':
        coord_trained.send_message(data['content'])
    else:
        return jsonify({'status': 'unknown command'}), 400

    return jsonify({'status': 'ok'})

# ── Evaluation trigger ───────────────────────────────────────────────

@app.route('/run_eval', methods=['POST'])
def run_eval():
    def _run():
        import subprocess
        subprocess.run(['python', 'evaluate.py'])
    threading.Thread(target=_run, daemon=True).start()
    return jsonify({'status': 'started'})

if __name__ == '__main__':
    app.run(debug=False, port=5000)