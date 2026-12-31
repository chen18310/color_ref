# 物品色彩分层参考 · 网页部署包

## 文件夹里有什么

| 文件 | 作用 |
|---|---|
| `app.py` | 界面，入口文件 |
| `core.py` | 检测、去背、聚类、明度分档、色名 |
| `requirements.txt` | 云端要装的依赖 |
| `yolov8n.onnx` | YOLOv8 检测模型（12.2MB），自动框选靠它 |
| `README.md` | 本文件 |

## 更新已有仓库（你已经部署过一次，走这条）

GitHub 仓库里加一个文件不用重新建仓库：

1. 打开自己的仓库页面
2. 点 `Add file` → `Upload files`
3. 把 `app.py`、`core.py`、`requirements.txt`、`yolov8n.onnx` 四个文件一起拖进去
   - 同名文件会自动覆盖，不用先删旧的
   - 文件名必须在同一层，不要拖进子文件夹
4. 页面下方 `Commit changes`
5. 等 2～4 分钟，Streamlit Cloud 会自己重新构建（`Manage app` 可以看日志）

**怎么算成功了**：打开网页，模式那里能看到「自动识别（YOLO）」，上传照片后自动出框、不再提示只能手动框选。

## 首次部署（没建过仓库才看）

1. 浏览器打开 `github.com`，登录
2. 右上角 `+` → `New repository`：名字 `color-ref`，选 `Public`，点 `Create repository`
3. 点 `uploading an existing file`（或 Add file → Upload files），把上面 4 个代码/模型文件拖进去
4. 点 `Commit changes`
5. 打开 `share.streamlit.io`，用 GitHub 账号登录授权
6. `Create app` → `Deploy a public app from GitHub`
   - Repository 选 `用户名/color-ref`
   - Branch 选 `main`
   - Main file path 填 `app.py`
7. 点 `Deploy`，等 2～4 分钟

完成后网址形如：

```
https://color-ref-xxxx.streamlit.app
```

## 为什么用 onnx 而不是 ultralytics

云端免费版只有约 1GB 内存。Linux 上装 `torch` 会拉 2GB 以上带 CUDA 的包，构建会失败或内存爆掉。
所以云端走 `onnxruntime`（只有几十 MB），跑同一份 `yolov8n.onnx`，检测结果和本地 torch 版几乎一致，速度还更快（本地实测 0.78 秒 vs 8.3 秒）。

检测到物体后，每个物体仍然用 grabCut 精修边缘，再做色块、明度分档、色卡。

## 两个要知道的点

- **冷启动**：免费版没人访问时会休眠，下次打开要等 20～40 秒唤醒（显示 "Zzzz" 就是在唤醒）。
- **公开可见**：任何拿到网址的人都能用，不要用它处理私人照片。
- **只认 80 类**：模型是 COCO 80 类（人、杯子、书、手机、碗、瓶、键盘……）。泡面碗、折纸这类没在名单里的检测不出来，用「手动框选」兜底。

## 本地运行

```bash
cd color_ref_cloud
D:\color_ref\.venv\Scripts\activate
streamlit run app.py
```

本地 `.venv` 里 ultralytics 和 onnxruntime 都有，会优先走 onnx 权重。
