# -*- coding: utf-8 -*-
import numpy as np
import cv2
import streamlit as st
from PIL import Image
from core import (cutout, palette, quantize, notan, white_balance,
                  color_name, suggest_k)

st.set_page_config(page_title="物品色彩分层参考", layout="wide")
st.title("物品色彩分层参考")
st.caption("上传物品照片 → 去背 → 色块 → 明度分档 → 色卡")


def show(img, cap):
    try:
        st.image(img, caption=cap, width="stretch")
    except TypeError:
        st.image(img, caption=cap, use_container_width=True)


with st.sidebar:
    st.subheader("主体范围")
    manual = st.checkbox("手动框选（更准）", value=True)
    if manual:
        x1 = st.slider("左", 0.0, 0.8, 0.15, 0.01)
        y1 = st.slider("上", 0.0, 0.8, 0.10, 0.01)
        x2 = st.slider("右", 0.2, 1.0, 0.85, 0.01)
        y2 = st.slider("下", 0.2, 1.0, 0.90, 0.01)
    else:
        x1 = y1 = x2 = y2 = None

    st.subheader("颜色")
    auto_k = st.checkbox("自动选 k（轮廓系数）", value=False)
    k = st.slider("色块数量 k", 3, 10, 6, disabled=auto_k)

    st.subheader("其他")
    lv = st.radio("明度分档", [3, 4], index=0, horizontal=True)
    wb = st.checkbox("白平衡校正", value=False)

up = st.file_uploader("上传一张物品照片", type=["jpg", "jpeg", "png"])

if up is None:
    st.info("建议：白纸背景、物品居中、光从侧面来。框选不准时把四个滑块往里收。")
else:
    rgb = np.array(Image.open(up).convert("RGB"))
    if wb:
        rgb = white_balance(rgb)

    rect = (x1, y1, x2, y2) if manual else None

    with st.spinner("正在分析…"):
        body, mask = cutout(rgb, rect=rect)
        if auto_k:
            k_use, score = suggest_k(rgb, mask)
        else:
            k_use, score = k, None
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

    if score is not None:
        st.caption(f"轮廓系数推荐 k={k_use}，得分 {score:.3f}")

    st.subheader("色卡")
    cols = st.columns(min(len(centers), 5))
    for i, (c, p) in enumerate(zip(centers, counts)):
        hexv = f"#{c[0]:02X}{c[1]:02X}{c[2]:02X}"
        with cols[i % len(cols)]:
            st.markdown(
                f"<div style='background:{hexv};height:70px;border-radius:6px;"
                f"border:1px solid #ddd'></div>",
                unsafe_allow_html=True)
            st.write(f"**{hexv}**")
            st.write(color_name(c))
            st.write(f"占比 {p:.0%}")

    ok, buf = cv2.imencode(".png", cv2.cvtColor(q, cv2.COLOR_RGB2BGR))
    if ok:
        st.download_button("下载色块版 PNG", buf.tobytes(), "quant.png",
                           "image/png")

    with st.expander("这个结果是怎么来的"):
        st.write("主体分割 → Lab 色彩空间聚类 → 明度对比度拉伸后分档。"
                 "颜色是这张照片里的颜色分布，不是物体真实色值；"
                 "换光线重拍，色卡会变。")
