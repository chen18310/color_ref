# -*- coding: utf-8 -*-
"""物品色彩分层核心函数。"""
import numpy as np
import cv2
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 模型下载好之后改成 True，即可切换成 rembg 深度学习去背
USE_REMBG = False


def clean_mask(mask, ksize=7):
    """去掉零散碎片，只保留最大的一块"""
    m = mask.astype(np.uint8) * 255
    k = np.ones((ksize, ksize), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab == i).astype(np.uint8) * 255
    return m > 0


def cutout(rgb, bgcolor=(255, 255, 255), rect=None, margin=0.06, iters=10,
           model="u2net"):
    """去背。rect=(x1,y1,x2,y2) 为归一化坐标，None 则自动留边"""
    if USE_REMBG:
        from rembg import remove, new_session
        from PIL import Image
        out = np.array(remove(Image.fromarray(rgb), session=new_session(model)))
        mask = out[:, :, 3] > 30
        body = out[:, :, :3].copy()
    else:
        h, w = rgb.shape[:2]
        scale = min(1.0, 900.0 / max(h, w))
        small = cv2.resize(rgb, (int(w * scale), int(h * scale))) if scale < 1 else rgb
        sh, sw = small.shape[:2]

        if rect is None:
            mx, my = int(sw * margin), int(sh * margin)
            x1, y1, x2, y2 = mx, my, sw - mx, sh - my
        else:
            x1, y1, x2, y2 = [int(v * (sw if i % 2 == 0 else sh)) for i, v in enumerate(rect)]

        x1, y1 = max(1, x1), max(1, y1)
        x2, y2 = min(sw - 2, x2), min(sh - 2, y2)
        if x2 - x1 < 10 or y2 - y1 < 10:
            raise ValueError("框选区域太小，请重新框一下")

        bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
        m0 = np.zeros((sh, sw), np.uint8)
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        cv2.grabCut(bgr, m0, (x1, y1, x2 - x1, y2 - y1), bgd, fgd, iters,
                    cv2.GC_INIT_WITH_RECT)
        m_small = np.isin(m0, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8)

        mask = cv2.resize(m_small, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        body = rgb.copy()

    mask = clean_mask(mask)
    body[~mask] = bgcolor
    return body, mask


def palette(rgb, mask, k=6, sample_max=20000, random_state=0, denoise=True,
            min_ratio=None):
    """取色板：Lab 空间聚类，返回 (每像素类别, 颜色中心, 占比)

    denoise=True 先做保边平滑，并把被丢弃的小簇就近合并，
    避免 k 很大时出现彩色碎点和白洞。
    k 可以给到十几二十几（画作用），碎点会更多，靠 medianBlur 压。
    """
    src = cv2.bilateralFilter(rgb, 9, 60, 60) if denoise else rgb

    pixels = src[mask]
    if len(pixels) < 10:
        raise ValueError("主体像素太少，检查掩码")
    rs = np.random.RandomState(random_state)
    sample_max = max(sample_max, k * 2000)
    idx = rs.choice(len(pixels), min(sample_max, len(pixels)), replace=False)
    lab = cv2.cvtColor(pixels[idx].reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(-1, 3)

    k = int(min(k, len(np.unique(lab, axis=0))))
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(lab)

    lab_all = cv2.cvtColor(src.reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(-1, 3)
    labels = km.predict(lab_all).reshape(src.shape[:2])

    centers = cv2.cvtColor(km.cluster_centers_.astype(np.uint8).reshape(-1, 1, 3),
                           cv2.COLOR_Lab2RGB).reshape(-1, 3)
    counts = np.bincount(labels.ravel(), minlength=k) / labels.size

    if min_ratio is None:
        min_ratio = 0.005 if k <= 8 else 0.002
    keep = [i for i in range(k) if counts[i] > min_ratio]
    if not keep:
        keep = [int(np.argmax(counts))]
    keep = sorted(keep, key=lambda i: -counts[i])
    keep = np.array(keep)

    new_labels = np.full(labels.shape, -1, dtype=np.int32)
    for new_i, old_i in enumerate(keep):
        new_labels[labels == old_i] = new_i

    lab_ctr = km.cluster_centers_
    for old_i in range(k):
        if old_i in keep:
            continue
        nearest = int(np.argmin(
            np.linalg.norm(lab_ctr[keep] - lab_ctr[old_i], axis=1)))
        new_labels[labels == old_i] = nearest

    if denoise:
        ks = 3 if k <= 10 else 5
        tmp = new_labels.copy()
        tmp[tmp < 0] = 0
        tmp = cv2.medianBlur(tmp.astype(np.uint8), ks).astype(np.int32)
        tmp[~mask] = -1
        new_labels = tmp

    return new_labels, centers[keep], counts[keep]


def suggest_k(rgb, mask, kmin=3, kmax=6, sample_max=8000, random_state=0):
    """用轮廓系数自动推荐 k"""
    pixels = rgb[mask]
    rs = np.random.RandomState(random_state)
    idx = rs.choice(len(pixels), min(sample_max, len(pixels)), replace=False)
    lab = cv2.cvtColor(pixels[idx].reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(-1, 3)
    lab = lab.astype(np.float64)
    kmax = int(min(kmax, len(np.unique(lab, axis=0))))

    best_s, best_k = -1.0, kmin
    for kk in range(kmin, kmax + 1):
        km = KMeans(n_clusters=kk, n_init=5, random_state=random_state).fit(lab)
        try:
            s = silhouette_score(lab, km.labels_)
        except ValueError:
            continue
        if s > best_s:
            best_s, best_k = float(s), kk
    if best_s < 0:
        return kmin, 0.0
    return best_k, best_s


def quantize(rgb, mask, labels, centers, bgcolor=(255, 255, 255)):
    out = np.tile(np.array(bgcolor, dtype=np.uint8), (rgb.shape[0], rgb.shape[1], 1))
    valid = mask & (labels >= 0)
    out[valid] = centers[labels[valid]]
    return out


def notan(rgb, mask, levels=3):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lo, hi = np.percentile(gray[mask], [2, 98])
    g = np.clip((gray - lo) / (hi - lo + 1e-6), 0, 1) * 255
    edges = [85, 170] if levels == 3 else [64, 128, 191]
    idx = np.digitize(g, edges).astype(np.uint8)
    step = 255 // (levels - 1)
    vis = (idx * step).astype(np.uint8)
    vis[~mask] = 255
    return idx, vis


def white_balance(rgb, mode="gray"):
    if mode == "none":
        return rgb
    f = rgb.astype(np.float32)
    white = f.reshape(-1, 3).mean(axis=0)
    white = np.clip(white, 1, 255)
    f = f / white * white.mean()
    return np.clip(f, 0, 255).astype(np.uint8)


def color_name(rgb):
    hsv = cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2HSV)[0, 0]
    h, s, v = int(hsv[0]) * 2, int(hsv[1]), int(hsv[2])

    if s < 22:
        if v > 200:
            return "白"
        if v > 150:
            return "浅灰"
        if v > 90:
            return "中灰"
        if v > 45:
            return "深灰"
        return "黑"

    if s < 95 and v > 140 and 20 <= h < 65:
        return "米色"

    if h < 15 or h >= 345:
        hue = "红"
    elif h < 40:
        hue = "橙"
    elif h < 70:
        hue = "黄"
    elif h < 170:
        hue = "绿"
    elif h < 200:
        hue = "青"
    elif h < 260:
        hue = "蓝"
    elif h < 310:
        hue = "紫"
    else:
        hue = "洋红"

    light = "深" if v < 70 else ("浅" if v > 195 else "")
    grayf = "灰调" if s < 90 else ""
    return f"{light}{grayf}{hue}"


# ---------------- YOLO 物体检测 ----------------

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

CN_NAMES = {
    "person": "人", "cup": "杯子", "bottle": "瓶子", "book": "书",
    "cell phone": "手机", "laptop": "笔记本电脑", "keyboard": "键盘",
    "mouse": "鼠标", "backpack": "背包", "handbag": "手提包",
    "scissors": "剪刀", "vase": "花瓶", "potted plant": "盆栽",
    "bowl": "碗", "chair": "椅子", "dining table": "桌子",
    "clock": "时钟", "teddy bear": "毛绒玩具", "umbrella": "伞",
    "apple": "苹果", "banana": "香蕉", "orange": "橙子", "carrot": "胡萝卜",
    "cake": "蛋糕", "donut": "甜甜圈", "sandwich": "三明治",
    "remote": "遥控器", "tv": "电视", "bicycle": "自行车", "car": "汽车",
}

_ONNX_SESSION = None
_DETECTOR = None


def _letterbox(img, new=640, color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new / h, new / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh))
    out = np.full((new, new, 3), color, np.uint8)
    top, left = (new - nh) // 2, (new - nw) // 2
    out[top:top + nh, left:left + nw] = resized
    return out, r, left, top


def detect_onnx(rgb, model_path="yolov8n.onnx", conf=0.35, iou=0.45,
                max_n=6, min_area=2500):
    """用 ONNX Runtime 跑 YOLOv8，不需要装 torch"""
    global _ONNX_SESSION
    if _ONNX_SESSION is None:
        import onnxruntime as ort
        _ONNX_SESSION = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"])

    img, r, dx, dy = _letterbox(rgb)
    x = img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    out = _ONNX_SESSION.run(
        None, {_ONNX_SESSION.get_inputs()[0].name: x})[0]

    pred = out[0].T
    cls_scores = pred[:, 4:]
    cls_ids = cls_scores.argmax(1)
    scores = cls_scores[np.arange(len(cls_ids)), cls_ids]
    keep = scores > conf
    if not keep.any():
        return []

    boxes = pred[keep, :4]
    scores = scores[keep]
    cls_ids = cls_ids[keep]

    xy = np.empty((len(boxes), 4), np.float32)
    xy[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2 - dx) / r
    xy[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2 - dy) / r
    xy[:, 2] = (boxes[:, 0] + boxes[:, 2] / 2 - dx) / r
    xy[:, 3] = (boxes[:, 1] + boxes[:, 3] / 2 - dy) / r

    index = cv2.dnn.NMSBoxes(xy.tolist(), scores.tolist(), conf, iou)
    if len(index) == 0:
        return []

    h, w = rgb.shape[:2]
    items = []
    for i in np.array(index).flatten():
        x1, y1, x2, y2 = [int(v) for v in xy[i]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if (x2 - x1) * (y2 - y1) < min_area:
            continue
        name = COCO_NAMES[int(cls_ids[i])]
        items.append((name, float(scores[i]), (x1, y1, x2, y2)))

    items.sort(key=lambda t: -((t[2][2] - t[2][0]) * (t[2][3] - t[2][1])))
    return items[:max_n]


def detect_ultralytics(rgb, model="yolov8n.pt", conf=0.35, max_n=6,
                       min_area=2500):
    """用 ultralytics + torch 跑检测（本地有装时用这个）"""
    global _DETECTOR
    if _DETECTOR is None:
        from ultralytics import YOLO
        _DETECTOR = YOLO(model)
    res = _DETECTOR.predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                            conf=conf, verbose=False)[0]
    h, w = rgb.shape[:2]
    out = []
    for box in res.boxes:
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        name = res.names[int(box.cls[0])]
        score = float(box.conf[0])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if (x2 - x1) * (y2 - y1) < min_area:
            continue
        out.append((name, score, (x1, y1, x2, y2)))
    out.sort(key=lambda t: -((t[2][2] - t[2][0]) * (t[2][3] - t[2][1])))
    return out[:max_n]


def detector_available(onnx_path="yolov8n.onnx"):
    """先看有没有 onnx 权重，再看 ultralytics 能不能用"""
    import os
    if os.path.exists(onnx_path):
        try:
            import onnxruntime  # noqa: F401
            return True
        except Exception:
            pass
    try:
        import ultralytics  # noqa: F401
        return True
    except Exception:
        return False


def detect_objects(rgb, conf=0.35, onnx_path="yolov8n.onnx", pt_path="yolov8n.pt",
                   max_n=6):
    """统一入口：有 onnx 走 onnx，否则走 ultralytics"""
    import os
    if os.path.exists(onnx_path):
        return detect_onnx(rgb, model_path=onnx_path, conf=conf, max_n=max_n)
    return detect_ultralytics(rgb, model=pt_path, conf=conf, max_n=max_n)


def draw_boxes(rgb, items, cn=True):
    """把检测框画到图上看效果"""
    vis = rgb.copy()
    for name, score, (x1, y1, x2, y2) in items:
        label = f"{CN_NAMES.get(name, name) if cn else name} {score:.2f}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 80, 0), 3)
        ty = y1 + 26 if y1 > 28 else y2 - 10
        cv2.putText(vis, label, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.85, (255, 80, 0), 2, cv2.LINE_AA)
    return vis


def cutout_with_box(rgb, box, bgcolor=(255, 255, 255), pad=0.06, iters=4):
    """用检测框做 grabCut 精修。只在裁剪区内计算，速度快很多"""
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = box
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
    cx2, cy2 = min(w, x2 + px), min(h, y2 + py)
    crop = rgb[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return rgb.copy(), np.zeros((h, w), bool)

    ch, cw = crop.shape[:2]
    scale = min(1.0, 600.0 / max(ch, cw))
    small = cv2.resize(crop, (int(cw * scale), int(ch * scale))) if scale < 1 else crop
    sh, sw = small.shape[:2]

    m0 = np.zeros((sh, sw), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), m0,
                (2, 2, sw - 4, sh - 4), bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    m_small = np.isin(m0, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8)

    m_crop = cv2.resize(m_small, (cw, ch), interpolation=cv2.INTER_NEAREST)
    mask = np.zeros((h, w), bool)
    mask[cy1:cy2, cx1:cx2] = m_crop.astype(bool)
    mask = clean_mask(mask)

    body = rgb.copy()
    body[~mask] = bgcolor
    return body, mask
