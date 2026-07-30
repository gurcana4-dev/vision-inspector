import ssl, urllib.request, json, base64, cv2, numpy as np

ctx = ssl._create_unverified_context()
H = 'https://127.0.0.1:5001'

def g(url, data=None):
    body = json.dumps(data).encode() if data else None
    req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'} if data else {})
    return json.loads(urllib.request.urlopen(req, context=ctx, timeout=60).read())

try:
    # 1. Ping
    assert g(f'{H}/api/vision/ping')['status'] == 'ok'
    print('1. PING: OK')

    # 2. Modules
    m = g(f'{H}/api/vision/modules')
    assert len(m['modules']) == 3
    print('2. MODULES: 3 OK')

    # 3. Frontend
    r = urllib.request.urlopen(f'{H}/', context=ctx, timeout=10)
    html = r.read().decode()
    assert 'Vision Inspector Pro' in html
    print(f'3. FRONTEND: {len(html)} bytes OK')

    # 4. Count
    img = np.ones((400, 600, 3), dtype=np.uint8) * 200
    for i in range(3): cv2.circle(img, (100+i*80, 150), 30, (50, 50, 200), -1)
    for i in range(2): cv2.rectangle(img, (380+i*90, 100), (440+i*90, 160), (50, 200, 50), -1)
    pts = np.array([[300, 300], [340, 250], [380, 300]], np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(img, [pts], (200, 200, 50))
    pts2 = np.array([[420, 300], [460, 250], [500, 300]], np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(img, [pts2], (200, 200, 50))
    _, buf = cv2.imencode('.jpg', img)
    r = g(f'{H}/api/vision/count', {'image': base64.b64encode(buf).decode()})
    assert r['data']['total'] == 7
    print(f'4. COUNT: {r["data"]["total"]} nesne OK')

    # 5. Presence
    r = g(f'{H}/api/vision/presence', {'image': base64.b64encode(buf).decode(), 'expected': 6})
    assert r['data']['detected_count'] == 7
    print(f'5. PRESENCE: {r["data"]["detected_count"]} tespit OK')

    # 6. Inkjet
    img2 = np.ones((200, 600, 3), dtype=np.uint8) * 240
    cv2.putText(img2, 'LOT: BATCH123', (80, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2)
    cv2.putText(img2, 'SKT: 12/2028', (80, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2)
    _, buf2 = cv2.imencode('.jpg', img2)
    r = g(f'{H}/api/vision/inkjet', {'image': base64.b64encode(buf2).decode()})
    assert r['data']['batch_no'] == 'BATCH123', f'Expected BATCH123 got {r["data"]["batch_no"]}'
    assert r['data']['skt'] == '12/2028'
    print(f'6. INKJET: BN={r["data"]["batch_no"]} SKT={r["data"]["skt"]} OK')

    # 7. Stats
    r = g(f'{H}/api/vision/stats')
    assert 'stats' in r
    print(f'7. STATS: {len(r["stats"])} modul OK')

    # 8. History
    r = g(f'{H}/api/vision/history')
    assert 'data' in r
    print(f'8. HISTORY: {len(r["data"])} kayit OK')

    # 9. Reference
    r = g(f'{H}/api/vision/reference/inkjet', {'image': base64.b64encode(buf).decode(), 'label': 'test'})
    assert r['saved']
    print('9. REFERENCE: saved OK')

    # 10. Camera Proxy
    r = g(f'{H}/api/vision/camera/serve', {'image': base64.b64encode(buf2).decode(), 'module': 'inkjet'})
    assert r['data']['batch_no'] == 'BATCH123'
    print('10. CAMERA PROXY: OK')

    print('\nALL 10 TESTS PASSED')

except Exception as e:
    print(f'TEST FAILED: {e}')
    import traceback
    traceback.print_exc()
