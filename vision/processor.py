import cv2
import numpy as np
import re, sys
from datetime import datetime

def _to_native(obj):
    if isinstance(obj, dict):
        return {k: _to_native(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_to_native(v) for v in obj]
    elif hasattr(obj, 'dtype') and hasattr(obj, 'item'):
        # numpy scalar types
        return obj.item()
    elif isinstance(obj, np.ndarray):
        return _to_native(obj.tolist())
    elif isinstance(obj, bytes):
        return obj.decode('utf-8', errors='replace')
    elif isinstance(obj, (np.integer, np.floating, np.bool_, np.complexfloating)):
        return obj.item()
    return obj

# ============================================================
# MODULE 1: Inkjet Okuyucu (Batch No / SKT)
# ============================================================
class InkjetReader:
    def __init__(self):
        self.reader = None

    def _get_reader(self):
        if self.reader is None:
            try:
                import easyocr
                self.reader = easyocr.Reader(['tr', 'en'], gpu=False)
            except ImportError:
                raise RuntimeError("EasyOCR paketi kurulu değil. Kurmak için: pip install easyocr")
        return self.reader

    def preprocess(self, img):
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        blurred = cv2.GaussianBlur(enhanced, (3,3), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        return cleaned

    def _sanitize_text(self, text):
        import unicodedata
        result = []
        for ch in text:
            if ord(ch) < 32 and ch not in '\n\r\t':
                continue
            cat = unicodedata.category(ch)
            # Keep letters, numbers, punctuation, symbols, spaces
            if cat.startswith(('L','N','P','Z','S')) or ch in '-/:.':
                # Filter out box-drawing and block characters
                if 0x2500 <= ord(ch) <= 0x25FF:
                    result.append(' ')
                else:
                    result.append(ch)
            else:
                result.append(' ')
        return ''.join(result).strip()

    def extract_text(self, img_bytes):
        import os as _os
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return {"error": "Görüntü okunamadı"}

        processed = self.preprocess(img)
        reader = self._get_reader()
        # Suppress EasyOCR progress bar (uses Unicode chars that break on Windows cp1254)
        old_stderr = sys.stderr
        try:
            sys.stderr = open(_os.devnull, 'w')
            results = reader.readtext(processed, paragraph=False, decoder='greedy')
        finally:
            sys.stderr.close()
            sys.stderr = old_stderr
        extracted = []
        for bbox, text, conf in results:
            if conf > 0.3:
                clean = self._sanitize_text(text.strip())
                extracted.append({"text": clean, "confidence": round(float(conf), 3), "bbox": bbox})

        combined_text = " ".join([e["text"] for e in extracted])
        parsed = self._parse_fields(combined_text, extracted)
        parsed["raw_text"] = combined_text
        parsed["extracted"] = extracted
        parsed["ocr_confidence"] = float(round(float(np.mean([e["confidence"] for e in extracted])), 3)) if extracted else 0.0
        return _to_native(parsed)

    def _parse_fields(self, text, extracted):
        result = {"batch_no": None, "skt": None, "batch_confidence": 0, "skt_confidence": 0}
        text_upper = text.upper()
        # Process each extracted text line individually for better separation
        for item in extracted:
            line = item["text"].strip().upper()
            conf = item["confidence"]
            # SKT detection
            skt_pats = [
                r'(?:SKT|SON.?KULLANMA|EXP|ETD|EXPDATE)[:\s]*(\d{1,4}[\s./-]*\d{1,4})',
                r'(?:SKT|SON.?KULLANMA|EXP|ETD|EXPDATE)[:\s]*(\d{2}[\s./-]*\d{2}[\s./-]*\d{2,4})',
            ]
            for pat in skt_pats:
                m = re.search(pat, line)
                if m:
                    raw = re.sub(r'[\s./-]', '', m.group(1))
                    if len(raw) == 4:
                        raw = f"**/{raw}" if raw.isdigit() else raw
                    elif len(raw) == 6:
                        try:
                            dt = datetime.strptime(raw, "%m%Y")
                            if 2000 <= dt.year <= 2100:
                                raw = f"{raw[:2]}/{raw[2:]}"
                        except:
                            pass
                    if not result["skt"]:
                        result["skt"] = raw
                        result["skt_confidence"] = max(result["skt_confidence"], conf)
                    break
            # Batch No detection
            batch_pats = [
                r'(?:LOT|BATCH|PARTI|BN|BATCHNO)[:\s]*([A-Z0-9]{2,15})',
                r'(?:NO|NR)[:\s]*([A-Z0-9]{2,10})',
            ]
            if not result["batch_no"]:
                for pat in batch_pats:
                    m = re.search(pat, line)
                    if m:
                        val = m.group(1)
                        # Clean: stop at next field indicator
                        val = re.split(r'(?:SKT|EXP|LOT|BATCH|PARTI)', val)[0]
                        if len(val) >= 2:
                            result["batch_no"] = val
                            result["batch_confidence"] = max(result["batch_confidence"], conf)
                            break
        # Fallback: scan full text for date patterns if SKT not found
        if not result["skt"]:
            for m in re.finditer(r'(\d{2})[\s./-]*(\d{4})', text_upper):
                try:
                    dt = datetime.strptime(m.group(1)+m.group(2), "%m%Y")
                    if 2000 <= dt.year <= 2100:
                        result["skt"] = f"{m.group(1)}/{m.group(2)}"
                        break
                except:
                    pass
        # Fallback: find alphanumeric batch codes
        if not result["batch_no"]:
            for item in extracted:
                tokens = re.findall(r'[A-Z0-9]{4,12}', item["text"].upper())
                for t in tokens:
                    if re.match(r'[A-Z][A-Z0-9]{3,11}', t) and not re.match(r'^\d+$', t):
                        result["batch_no"] = t
                        result["batch_confidence"] = item["confidence"]
                        break
                if result["batch_no"]:
                    break
        return result


# ============================================================
# MODULE 2: Nesne Sayıcı (yuvarlak / kare / üçgen)
# ============================================================
class ObjectCounter:
    SHAPE_NAMES = {
        'circle': 'Yuvarlak',
        'square': 'Kare',
        'triangle': 'Üçgen',
        'rectangle': 'Dikdörtgen',
        'polygon': 'Çokgen',
        'unknown': 'Belirsiz'
    }

    def process(self, img_bytes, min_area=100, max_area=100000, circularity_thresh=0.75):
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return {"error": "Görüntü okunamadı"}

        original = img.copy()
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5,5), 0)
        # Adaptive threshold for varying lighting
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
        # Morphological cleanup
        kernel = np.ones((3,3), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        shapes = {'circle': 0, 'square': 0, 'triangle': 0, 'rectangle': 0, 'polygon': 0, 'unknown': 0}
        details = []
        annotated = original.copy()

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0:
                continue

            shape_type = self._classify(cnt, area, perimeter, circularity_thresh)
            if shape_type:
                shapes[shape_type] = shapes.get(shape_type, 0) + 1
                M = cv2.moments(cnt)
                cx = int(M['m10'] / M['m00']) if M['m00'] != 0 else 0
                cy = int(M['m01'] / M['m00']) if M['m00'] != 0 else 0
                color = self._shape_color(shape_type)
                cv2.drawContours(annotated, [cnt], -1, color, 2)
                cv2.putText(annotated, str(shapes[shape_type]), (cx-10, cy+5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                details.append({
                    "type": shape_type,
                    "label": self.SHAPE_NAMES.get(shape_type, shape_type),
                    "area": round(area, 1),
                    "center": {"x": int(cx), "y": int(cy)}
                })

        # Encode annotated image
        _, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        annotated_b64 = base64_encode(buffer)

        return _to_native({
            "counts": shapes,
            "total": sum(shapes.values()),
            "details": details,
            "annotated_image": annotated_b64,
            "image_size": {"width": w, "height": h}
        })

    def _classify(self, contour, area, perimeter, circularity_thresh):
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        epsilon = 0.035 * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        vertices = len(approx)

        if circularity > circularity_thresh and vertices > 5:
            return 'circle'
        if vertices == 3:
            return 'triangle'
        if vertices == 4:
            x, y, bw, bh = cv2.boundingRect(contour)
            aspect = bw / float(bh) if bh > 0 else 1
            if 0.8 <= aspect <= 1.2:
                return 'square'
            return 'rectangle'
        if vertices > 4:
            return 'polygon'
        return 'unknown'

    def _shape_color(self, shape):
        colors = {
            'circle': (0, 255, 0),
            'square': (255, 0, 0),
            'triangle': (0, 255, 255),
            'rectangle': (255, 165, 0),
            'polygon': (255, 0, 255),
            'unknown': (128, 128, 128)
        }
        return colors.get(shape, (255, 255, 255))


# ============================================================
# MODULE 3: Varlık / Eksik Ürün Kontrolü
# ============================================================
class PresenceChecker:
    def check(self, img_bytes, expected_count=None, method='contour'):
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return {"error": "Görüntü okunamadı"}

        original = img.copy()
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5,5), 0)
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
        kernel = np.ones((3,3), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Filter reasonable object sizes
        img_area = h * w
        min_obj_area = img_area * 0.005
        max_obj_area = img_area * 0.6
        valid_contours = [c for c in contours if min_obj_area < cv2.contourArea(c) < max_obj_area]
        detected_count = len(valid_contours)

        annotated = original.copy()
        items = []
        for i, cnt in enumerate(valid_contours):
            area = cv2.contourArea(cnt)
            M = cv2.moments(cnt)
            cx = int(M['m10'] / M['m00']) if M['m00'] != 0 else 0
            cy = int(M['m01'] / M['m00']) if M['m00'] != 0 else 0
            x, y, bw, bh = cv2.boundingRect(cnt)
            color = (0, 255, 0) if (expected_count is None or i < expected_count) else (0, 0, 255)
            cv2.drawContours(annotated, [cnt], -1, color, 2)
            cv2.rectangle(annotated, (x, y), (x+bw, y+bh), color, 1)
            cv2.putText(annotated, f"#{i+1}", (cx-12, cy+5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            items.append({
                "index": i+1,
                "area": round(area, 1),
                "center": {"x": cx, "y": cy},
                "bounds": {"x": x, "y": y, "width": bw, "height": bh}
            })

        result = {
            "detected_count": detected_count,
            "expected_count": expected_count,
            "items": items,
            "image_size": {"width": w, "height": h}
        }
        if expected_count is not None:
            result["status"] = "PASS" if detected_count >= expected_count else "FAIL"
            result["difference"] = detected_count - expected_count
            if result["difference"] > 0:
                result["message"] = f"Beklenen: {expected_count}, Tespit: {detected_count} ({result['difference']} fazla)"
            elif result["difference"] == 0:
                result["message"] = f"✓ Beklenen: {expected_count}, Tespit: {detected_count} (TAMAM)"
            else:
                result["message"] = f"✗ Beklenen: {expected_count}, Tespit: {detected_count} ({abs(result['difference'])} eksik)"
        else:
            result["status"] = "INFO"
            result["message"] = f"Tespit edilen ürün sayısı: {detected_count}"

        _, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        result["annotated_image"] = base64_encode(buffer)
        return _to_native(result)


def base64_encode(buf):
    import base64 as b64
    return b64.b64encode(buf).decode('utf-8')
