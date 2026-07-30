import os, sys, sqlite3, datetime, json, io, base64
from flask import Flask, jsonify, render_template, request, send_from_directory, send_file
from vision import InkjetReader, ObjectCounter, PresenceChecker

os.environ['PYTHONIOENCODING'] = 'utf-8'
app = Flask(__name__, static_folder='static', static_url_path='')
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'goruntu-pro-2026')
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024
ON_RENDER = os.environ.get('RENDER', '') or os.environ.get('PORT', '')

# Paths
BASE = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE, 'uploads')
REFERENCE_FOLDER = os.path.join(BASE, 'references')
CERT_FILE = os.path.join(BASE, '.certs', 'cert.pem')
KEY_FILE = os.path.join(BASE, '.certs', 'key.pem')
DB_PATH = os.path.join(BASE, 'goruntu.db')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REFERENCE_FOLDER, exist_ok=True)

# Processors
inkjet_reader = InkjetReader()
object_counter = ObjectCounter()
presence_checker = PresenceChecker()

# ===== Database =====
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as conn:
        conn.executescript('''
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                module TEXT NOT NULL,
                status TEXT NOT NULL,
                result TEXT,
                details TEXT,
                image_path TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS refs (
                module TEXT PRIMARY KEY,
                image_path TEXT NOT NULL,
                label TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        ''')
init_db()

# ===== Frontend =====
@app.route('/')
def index():
    return render_template('goruntu.html')

@app.route('/vision/manifest.json')
def manifest():
    return send_from_directory('static', 'vision_manifest.json')

@app.route('/vision/sw.js')
def sw():
    return send_from_directory('static', 'vision_sw.js')

# ===== API: Modules =====
@app.route('/api/vision/modules')
def api_modules():
    return jsonify({"modules": [
        {"id": "inkjet", "name": "Inkjet Okuyucu", "desc": "Batch No & SKT", "icon": "fa-print", "color": "#58a6ff"},
        {"id": "count", "name": "Nesne Sayıcı", "desc": "Şekil bazlı sayma", "icon": "fa-shapes", "color": "#3fb950"},
        {"id": "presence", "name": "Varlık Kontrolü", "desc": "Eksik/Fazla ürün", "icon": "fa-check-double", "color": "#d29922"},
    ]})

@app.route('/api/vision/ping')
def api_ping():
    return jsonify({"status": "ok", "time": datetime.datetime.now().isoformat()})

# ===== API: Process =====
def _get_image(req):
    if 'image' in req.files:
        return req.files['image'].read()
    if 'image' in req.form:
        data = req.form['image']
        if ',' in data: data = data.split(',')[1]
        return base64.b64decode(data)
    data = req.get_json(silent=True)
    if data and 'image' in data:
        raw = data['image']
        if ',' in raw: raw = raw.split(',')[1]
        return base64.b64decode(raw)
    return None

def _respond(data, status=200):
    return app.response_class(
        json.dumps(data, ensure_ascii=True, default=lambda o: o.item() if hasattr(o, 'item') else str(o)),
        status=status, mimetype='application/json'
    )

def _save(module, status, result, image_path=None):
    try:
        with get_db() as conn:
            conn.execute(
                'INSERT INTO history (module, status, result, details, image_path) VALUES (?,?,?,?,?)',
                (module, status, json.dumps(result), result.get('message', ''), image_path)
            )
    except: pass

@app.route('/api/vision/inkjet', methods=['POST'])
def api_inkjet():
    img = _get_image(request)
    if not img: return _respond({"error": "Görüntü gerekli"}, 400)
    try:
        result = inkjet_reader.extract_text(img)
        _save('inkjet', 'OK' if result.get('batch_no') or result.get('skt') else 'FAIL', result)
        return _respond({"data": result})
    except Exception as e:
        return _respond({"error": str(e)}, 500)

@app.route('/api/vision/count', methods=['POST'])
def api_count():
    img = _get_image(request)
    if not img: return _respond({"error": "Görüntü gerekli"}, 400)
    try:
        min_a = request.form.get('min_area', 100, type=int) or request.get_json(silent=True) or {}
        max_a = request.form.get('max_area', 100000, type=int) or request.get_json(silent=True) or {}
        if isinstance(min_a, dict): min_a = min_a.get('min_area', 100)
        if isinstance(max_a, dict): max_a = max_a.get('max_area', 100000)
        result = object_counter.process(img, min_area=int(min_a), max_area=int(max_a))
        _save('count', 'OK', result)
        return _respond({"data": result})
    except Exception as e:
        return _respond({"error": str(e)}, 500)

@app.route('/api/vision/presence', methods=['POST'])
def api_presence():
    img = _get_image(request)
    if not img: return _respond({"error": "Görüntü gerekli"}, 400)
    try:
        expected = request.form.get('expected', type=int) or request.get_json(silent=True) or {}
        if isinstance(expected, dict): expected = expected.get('expected')
        result = presence_checker.check(img, expected_count=expected)
        status = 'PASS' if result.get('status') == 'PASS' else 'FAIL' if result.get('status') == 'FAIL' else 'INFO'
        _save('presence', status, result)
        return _respond({"data": result})
    except Exception as e:
        return _respond({"error": str(e)}, 500)

# ===== API: References =====
@app.route('/api/vision/reference/<module>', methods=['GET', 'POST'])
def api_reference(module):
    ref_path = os.path.join(REFERENCE_FOLDER, f'{module}.jpg')
    if request.method == 'GET':
        if os.path.exists(ref_path):
            return send_file(ref_path, mimetype='image/jpeg')
        return _respond({"exists": False}, 404)
    img = _get_image(request)
    if not img: return _respond({"error": "Görüntü gerekli"}, 400)
    with open(ref_path, 'wb') as f:
        f.write(img)
    label = request.form.get('label', '') or request.get_json(silent=True) or {}
    if isinstance(label, dict): label = label.get('label', '')
    with get_db() as conn:
        conn.execute('INSERT OR REPLACE INTO refs (module, image_path, label) VALUES (?,?,?)',
                     (module, ref_path, label))
    return _respond({"saved": True, "module": module})

# ===== API: History/Stats =====
@app.route('/api/vision/history')
def api_history():
    module = request.args.get('module')
    limit = min(int(request.args.get('limit', 50)), 200)
    with get_db() as conn:
        if module:
            rows = conn.execute(
                'SELECT * FROM history WHERE module=? ORDER BY created_at DESC LIMIT ?', (module, limit)
            ).fetchall()
        else:
            rows = conn.execute('SELECT * FROM history ORDER BY created_at DESC LIMIT ?', (limit,)).fetchall()
    return _respond({"data": [dict(r) for r in rows]})

@app.route('/api/vision/stats')
def api_stats():
    with get_db() as conn:
        rows = conn.execute('''
            SELECT module, status, COUNT(*) as count FROM history
            GROUP BY module, status ORDER BY module
        ''').fetchall()
    stats = {}
    for r in rows:
        m = r['module']
        if m not in stats: stats[m] = {"total": 0, "pass": 0, "fail": 0, "info": 0}
        key = 'pass' if r['status'] in ('OK','PASS') else 'fail' if r['status'] in ('FAIL','ERROR') else 'info'
        stats[m][key] = r['count']
        stats[m]['total'] += r['count']
    return _respond({"stats": stats})

# ===== API: Camera proxy (for environments without direct getUserMedia) =====
@app.route('/api/vision/camera/serve', methods=['POST'])
def api_camera_serve():
    """Proxy endpoint: mobile sends camera frame, server processes and returns result."""
    img = _get_image(request)
    if not img: return _respond({"error": "Görüntü gerekli"}, 400)
    module = request.form.get('module', 'inkjet') or request.get_json(silent=True) or {}
    if isinstance(module, dict): module = module.get('module', 'inkjet')
    try:
        if module == 'inkjet':
            result = inkjet_reader.extract_text(img)
        elif module == 'count':
            result = object_counter.process(img)
        elif module == 'presence':
            result = presence_checker.check(img)
        else:
            return _respond({"error": "Geçersiz modül"}, 400)
        return _respond({"data": result})
    except Exception as e:
        return _respond({"error": str(e)}, 500)

# ===== Main =====
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5001))
    if ON_RENDER:
        # Render handles HTTPS, just serve HTTP
        print(f" * Running on Render - port {port}")
        app.run(debug=False, port=port, host='0.0.0.0')
    else:
        use_https = os.path.exists(CERT_FILE) and os.path.exists(KEY_FILE)
        if use_https:
            import ssl
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(CERT_FILE, KEY_FILE)
            print(f" * HTTPS enabled - https://0.0.0.0:{port}")
            app.run(debug=False, port=port, host='0.0.0.0', ssl_context=ctx)
        else:
            print(f" * WARNING: Camera won't work on mobile without HTTPS.")
            print(f" * Run 'python generate_cert.py' then restart, or deploy to Render.")
            app.run(debug=False, port=port, host='0.0.0.0')
