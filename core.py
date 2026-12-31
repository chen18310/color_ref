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


def palette(rgb, mask, k=6, sample_max=20000, random_state=0, denoise=True):
    """取色板：Lab 空间聚类，返回 (每像素类别, 颜色中心, 占比)

    denoise=True 先做保边平滑，并把被丢弃的小簇就近合并，
    避免 k 很大时出现彩色碎点和白洞。
    """
    src = cv2.bilateralFilter(rgb, 9, 60, 60) if denoise else rgb

    pixels = src[mask]
    if len(pixels) < 10:
        raise ValueError("主体像素太少，检查掩码")
    rs = np.random.RandomState(random_state)
    idx = rs.choice(len(pixels), min(sample_max, len(pixels)), replace=False)
    lab = cv2.cvtColor(pixels[idx].reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(-1, 3)

    k = int(min(k, len(np.unique(lab, axis=0))))
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(lab)

    lab_all = cv2.cvtColor(src.reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(-1, 3)
    labels = km.predict(lab_all).reshape(src.shape[:2])

    centers = cv2.cvtColor(km.cluster_centers_.astype(np.uint8).reshape(-1, 1, 3),
                           cv2.COLOR_Lab2RGB).reshape(-1, 3)
    counts = np.bincount(labels.ravel(), minlength=k) / labels.size

    keep = [i for i in range(k) if counts[i] > 0.005]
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
        tmp = new_labels.copy()
        tmp[tmp < 0] = 0
        tmp = cv2.medianBlur(tmp.astype(np.uint8), 3).astype(np.int32)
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

_DETECTOR = None


def get_detector(model="yolov8n.pt"):
    """加载并缓存 YOLO 模型，第一次会下载权重"""
    global _DETECTOR
    if _DETECTOR is None:
        from ultralytics import YOLO
        _DETECTOR = YOLO(model)
    return _DETECTOR


def detect_objects(rgb, model="yolov8n.pt", conf=0.35, max_n=6,
                   min_area=2500):
    """找出画面里的物体，返回 [(名称, 置信度, (x1,y1,x2,y2))]，按面积降序"""
    det = get_detector(model)
    res = det.predict(rgb, conf=conf, verbose=False)[0]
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


def draw_boxes(rgb, items):
    """把检测框画到图上看效果"""
    vis = rgb.copy()
    for name, score, (x1, y1, x2, y2) in items:
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 80, 0), 3)
        ty = y1 + 24 if y1 > 26 else y2 - 8
        cv2.putText(vis, f"{name} {score:.2f}", (x1 + 4, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 80, 0), 2,
                    cv2.LINE_AA)
    return vis


def cutout_with_box(rgb, box, bgcolor=(255, 255, 255), pad=0.06, iters=6):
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
