# 物品色彩分层参考 · 网页部署包

## 文件夹里有什么

| 文件 | 作用 |
|---|---|
| `app.py` | 界面，入口文件 |
| `core.py` | 去背、聚类、明度分档、色名 |
| `requirements.txt` | 云端要装的依赖 |
| `README.md` | 本文件 |

## 部署步骤（Streamlit Community Cloud，免费）

1. 浏览器打开 `github.com`，登录或注册
2. 右上角 `+` → `New repository`
   - Repository name 填 `color-ref`
   - 选 `Public`
   - 点 `Create repository`
3. 新仓库页面点 `uploading an existing file`（或 Add file → Upload files）
4. 把 `app.py`、`core.py`、`requirements.txt` 三个文件拖进去
5. 点下方 `Commit changes`
6. 打开 `share.streamlit.io`，用 GitHub 账号登录并授权
7. 点 `Create app` → `Deploy a public app from GitHub`
   - Repository 选 `你的用户名/color-ref`
   - Branch 选 `main`
   - Main file path 填 `app.py`
8. 点 `Deploy`，等 2～4 分钟构建

完成后会得到一个固定网址，形如：

```
https://color-ref-xxxx.streamlit.app
```

手机、教室电脑、别人电脑都能打开，只要联网。

## 两个要知道的点

- **冷启动**：免费版没人访问时会休眠，下次打开需要等 20～40 秒唤醒，页面显示 "Zzzz" 就是在唤醒。
- **公开可见**：任何拿到网址的人都能用，不要用它处理私人照片。

## 本地测试（可选）

```bash
cd color_ref_cloud
D:\color_ref\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## 关于去背

`core.py` 里 `USE_REMBG = False`，用的是 OpenCV grabCut，**不需要下载任何模型**，云端构建也快。

如果以后想换深度学习去背，需要额外装 `rembg onnxruntime` 并把模型一起上传，云端构建会明显变慢，不建议在期末这周折腾。
