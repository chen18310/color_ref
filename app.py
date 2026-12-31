# -*- coding: utf-8 -*-
import io
import numpy as np
import cv2
import streamlit as st
from PIL import Image
from core import (cutout, cutout_with_box, detect_objects, draw_boxes,
                  palette, quantize, notan, white_balance, color_name,
                  suggest_k, detector_available, CN_NAMES)

HAS_YOLO = detector_available()

st.set_page_config(page_title="物品色彩分层参考", layout="wide")
st.title("物品色彩分层参考")
st.caption("上传照片 → 找物体 → 出色块、明度分档和色卡")


def show(img, cap):
    try:
        st.image(img, caption=cap, width="stretch")
    except TypeError:
        st.image(img, caption=cap, use_container_width=True)


def chips(centers, counts):
    cols = st.columns(min(len(centers), 5))
    for i, (c, p) in enumerate(zip(centers, counts)):
        hexv = f"#{c[0]:02X}{c[1]:02X}{c[2]:02X}"
        with cols[i % len(cols)]:
            st.markdown(
                f"<div style='background:{hexv};height:64px;border-radius:5px;"
                f"border:1px solid #ddd'></div>", unsafe_allow_html=True)
            st.write(f"**{hexv}**")
            st.write(f"{color_name(c)} · {p:.0%}")


@st.cache_data(show_spinner=False)
def cached_detect(img_bytes, conf):
    rgb = np.array(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
    return detect_objects(rgb, conf=conf)


modes = ["手动框选（兜底）"]
if HAS_YOLO:
    modes.insert(0, "自动识别（YOLO）")

with st.sidebar:
    st.subheader("找物体的方式")
    mode = st.radio("模式", modes, index=0)
    if not HAS_YOLO:
        st.caption("没有找到检测模型，只能用手动框选。")

    if mode.startswith("自动"):
        conf = st.slider("检测置信度阈值", 0.15, 0.75, 0.35, 0.05)
        st.caption("调低能抓到更多，误检也会变多。只认 COCO 80 类常见物品。")
    else:
        x1 = st.slider("左", 0.0, 0.8, 0.15, 0.01)
        y1 = st.slider("上", 0.0, 0.8, 0.10, 0.01)
        x2 = st.slider("右", 0.2, 1.0, 0.85, 0.01)
        y2 = st.slider("下", 0.2, 1.0, 0.90, 0.01)

    st.subheader("颜色")
    auto_k = st.checkbox("自动选 k（轮廓系数）", value=False)
    k = st.slider("色块数量 k", 3, 36, 6, disabled=auto_k)
    st.caption("6 以内适合日常物品；12～24 适合色彩复杂的照片；"
               "24～36 留给画作平涂参考。k 越大越接近原图细节，相近色也越多。")

    st.subheader("其他")
    lv = st.radio("明度分档", [3, 4], index=0, horizontal=True)
    wb = st.checkbox("白平衡校正", value=False)

up = st.file_uploader("上传一张物品照片", type=["jpg", "jpeg", "png"])

if up is None:
    st.info("拍法：物品占画面大一些、光线从侧面来、背景别太杂。"
            "自动识别认不出时，换「手动框选」再跑一次。")
else:
    img_bytes = up.getvalue()
    base_rgb = np.array(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
    rgb = white_balance(base_rgb) if wb else base_rgb

    if mode.startswith("自动"):
        with st.spinner("正在检测物体…"):
            items = cached_detect(img_bytes, conf)
        if not items:
            st.warning("没检测到可识别的物体（模型只认常见的 80 类）。"
                       "请换「手动框选」模式，或调低置信度阈值。")
            st.stop()

        st.subheader("检测结果")
        show(draw_boxes(rgb, items), f"识别到 {len(items)} 个物体")

        for i, (name, score, box) in enumerate(items):
            zh = CN_NAMES.get(name, name)
            st.markdown(f"#### {zh} · 置信度 {score:.2f}")
            with st.spinner(f"正在分析 {name}…"):
                body, mask = cutout_with_box(rgb, box)
            if mask.sum() < 500:
                st.caption("这个物体的边界没抠出来，跳过。可以改用手动框选。")
                continue

            with st.spinner("正在取色…"):
                k_use, sc = suggest_k(rgb, mask, kmax=min(k, 10)) if auto_k else (k, None)
                labels, centers, counts = palette(rgb, mask, k=k_use)
                q = quantize(rgb, mask, labels, centers)
                idx, vis = notan(rgb, mask, levels=lv)

            c1, c2, c3 = st.columns(3)
            with c1:
                show(body, "去背主体")
            with c2:
                show(q, f"色块版 k={len(centers)}")
            with c3:
                show(vis, f"明度 {lv} 档")
            chips(centers, counts)

            ok, buf = cv2.imencode(".png", cv2.cvtColor(q, cv2.COLOR_RGB2BGR))
            if ok:
                st.download_button(f"下载「{name}」色块图", buf.tobytes(),
                                   f"{name}.png", "image/png",
                                   key=f"dl_{i}_{box[0]}")
    else:
        rect = (x1, y1, x2, y2)
        with st.spinner("正在分析…"):
            body, mask = cutout(rgb, rect=rect)
            k_use, sc = suggest_k(rgb, mask, kmax=min(k, 10)) if auto_k else (k, None)
            labels, centers, counts = palette(rgb, mask, k=k_use)
            q = quantize(rgb, mask, labels, centers)
            idx, vis = notan(rgb, mask, levels=lv)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            show(rgb, "原图")
        with c2:
            show(body, "去背主体")
        with c3:
            show(q, f"色块版 k={len(centers)}")
        with c4:
            show(vis, f"明度 {lv} 档")

        if sc is not None:
            st.caption(f"轮廓系数推荐 k={k_use}，得分 {sc:.3f}")

        st.subheader("色卡")
        chips(centers, counts)
        ok, buf = cv2.imencode(".png", cv2.cvtColor(q, cv2.COLOR_RGB2BGR))
        if ok:
            st.download_button("下载色块版 PNG", buf.tobytes(), "quant.png",
                               "image/png")

    with st.expander("这个结果是怎么来的"):
        st.write("YOLO 找出物体 → grabCut 精修边界 → Lab 空间聚类出色卡 → "
                 "明度对比度拉伸后分档。颜色是这张照片里的分布，"
                 "不是物体的真实色值；换光线重拍，色卡会变。")

