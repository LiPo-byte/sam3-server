# Depth Anything V2 Small

输入整张图片，输出每个像素的相对远近。服务使用官方
[Small Transformers 权重](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)
（约 99 MB，Apache 2.0），启动时从本地加载，不需要联网或 Hugging Face Token。

## 部署

在 NVIDIA GPU 服务器上，从 `depth-anything-v2/` 目录执行。需要与 Hi-SAM
相同的 `sam3-base:torch2.11-cu128` 镜像、带 GPU 支持的 Docker Compose，以及
已有的 `gpu-net` 网络。基础镜像尚未构建时，按 `../base/build.sh` 中的说明构建。

```bash
# 仅在 gpu-net 尚不存在时创建
docker network inspect gpu-net >/dev/null 2>&1 || docker network create gpu-net

bash scripts/download_model.sh
docker compose up -d --build
curl -fsS http://localhost:32104/health
```

默认权重目录为 `/data/models/depth-anything-v2`，下载用户需要对此目录有写权限。
如需改目录，先 `export DEPTH_MODEL_DIR=/你的/模型目录`，再执行下载和启动命令。
下载中断后重新执行脚本会断点续传；访问 Hugging Face 较慢时可用
`HF_ENDPOINT=https://hf-mirror.com bash scripts/download_model.sh`。
宿主机端口可通过 `DEPTH_PORT` 修改。浏览器测试页需要跨域访问，默认允许所有来源；
如需限制，启动前设置 `DEPTH_CORS_ORIGINS`（多个来源用逗号分隔）。

## API

- `GET /health`：模型加载成功后返回 `{"status":"ok","device":"cuda"}`。
- `POST /depth`：请求 JSON 为 `{"image":"<图片的 Base64>"}`，也接受 Base64 data URL。
  可选 `input_size`（默认 `518`，可选 `518`–`1036` 之间 14 的倍数，如 `770`、`1036`）：
  模型推理时图片短边的大致尺寸，越大边缘越精细，但更慢、更占显存。
  响应是与图片像素尺寸一致的 8 位彩色 PNG（`Content-Type: image/png`，Inferno 热力图）。
  **黄/亮是近，深紫是远**；按 2%–98% 分位数拉伸，避免个别极近或极远的像素把整张图压成一种颜色。
  只在同一张图内比较，不表示米数，也不识别物体。坐标对应图片文件实际存储的像素，不自动应用 EXIF 旋转。

```bash
python3 test/request.py /path/to/photo.jpg --out depth.png --input-size 770
```
