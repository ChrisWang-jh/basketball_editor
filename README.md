# BasketEdit

点选目标球员和篮球，查看全片逐帧分割回放，剪出可能持球的片段。无需标注篮筐。第二页可把片段按自选顺序拼成集锦。

## 启动

本机已配置 `basketedit` 环境。在仓库根目录执行以下命令。

```bash
conda activate basketedit
python run.py src
```

打开 [本地工作台](http://127.0.0.1:16666)。多卡机器可以指定 `--device cuda:6`，默认使用当前 CUDA 设备。没有 CUDA 时依次尝试 MPS 和 CPU。远程使用可通过 SSH 转发 16666 端口。

## 从点选到回放

1. 选择录像，在第 0 帧或其他清晰帧分别点选球员身体和篮球。两者可标在不同帧。即时预览显示 SAM2 分割，误选时可对当前目标添加排除点。
2. 点击 **追踪并剪辑**。SAM2 在每个镜头内传播分割结果。第一次标记前的画面会反向追踪。每个补标帧都会重置相应目标的追踪记忆。
3. 查看 **全片追踪回放**。绿色是球员，黄色是篮球，额外的黄圈帮助定位小球。底部显示从 0 开始的帧号、原片时间和分割框中心坐标。坐标原点为原片左上角，横向向右、纵向向下，单位是像素。
4. 暂停视频，或拖动右侧帧号，用 **上一帧** 和 **下一帧** 查看细节。**下一段漏球** 跳到下一个由选中变为未选中的位置，包括遮挡和出画。需要纠正时，找到目标重新清晰可见的帧，点击 **回到原片补标此帧**，点选相应目标并重新运行。
5. 持球片段可直接下载，也可以进入第二页，按播放顺序加入集锦并导出。

| 每帧状态 | 含义 |
| --- | --- |
| 手动标记 | 该帧使用手工提示生成的分割 |
| 已选中 | SAM2 给出了有效分割，外观核验通过 |
| 未检出 | 没有有效分割，或当前镜头没有该目标的标注 |
| 未选中 · 未通过外观核验 | 有候选区域，但与手工样本的匹配不足 |

DINO 将每帧分割出的前景与同一目标的手工样本比较。小球运动模糊时还会参考颜色、宽高比和轮廓面积。丢失后再次出现需要更高的相似度。未选中的帧不会沿用旧坐标，也不会补画估算的掩码。相同球衣、长期出画和严重遮挡仍可能导致跟错或漏检。简版没有独立的全画面重识别搜索，切镜后应在新镜头补标。

球在约三分之一秒内累计约 0.16 秒靠近球员时，程序将其视为疑似持球，前后分别留出 1 秒和 1.8 秒，同一镜头内的重叠区间会合并。这条规则可能包含运球、传接球或他人的球经过目标球员的画面，不判断投篮命中。

## 文件

- 标注自动保存在 `outputs/annotations/`，旧标注里的篮筐点会被忽略。
- 每次运行在 `outputs/<视频名>_<时间>/` 生成 `debug_tracking.mp4`。即使没有持球片段，也能查看全片。回放无声，每个解码帧对应一帧，按平均帧率播放。可变帧率视频以画面底部的原片时间为准。
- `attack_001.mp4` 等持球片段按原片时间戳裁剪，保留原有音轨，画面不带标记。拼接页只读取 `attack*` 片段。运行结束后临时抽帧和掩码会自动清理。

## 新机器安装

需要 Python 3.11、带 libx264 的 FFmpeg 和 ffprobe。Linux 上安装 Noto Sans CJK 可在导出的回放显示中文，缺少字体时使用英文。

```bash
git submodule update --init third_party/sam2
git clone --depth 1 https://github.com/facebookresearch/dinov2.git third_party/dinov2
python -m pip install -r requirements.txt
mkdir -p checkpoints
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt -o checkpoints/sam2.1_hiera_base_plus.pt
curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth -o checkpoints/dinov2_vits14_pretrain.pth
```

默认使用 [SAM2.1 Base+](https://github.com/facebookresearch/sam2) 和 [DINOv2 ViT-S/14](https://github.com/facebookresearch/dinov2)。如有 [DINOv3](https://github.com/facebookresearch/dinov3) ViT-S/16 的有效权重，可用以下命令切换。

```bash
git submodule update --init third_party/dinov3
python run.py src --dino-repo third_party/dinov3 --dino-checkpoint checkpoints/dinov3_vits16.pth
```
