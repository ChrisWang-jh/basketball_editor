# BasketEdit

点选球员和篮球，查看逐帧追踪回放，剪出疑似持球片段。无需标记篮筐。

## 启动

将视频放进 `assets/`，在仓库根目录执行 `uv run python run.py`。默认自动选卡，第一次使用会加载模型，之后复用。

| 方式 | 启动命令 |
| --- | --- |
| 自动选择 | `uv run python run.py` |
| 指定单卡 | `uv run python run.py --device cuda:6` |
| 指定多卡 | `uv run python run.py --device cuda:6,5,4,3` |

多卡时，第一张卡维护球员追踪记忆并做 DINOv3 核验，其余卡每批处理 8 帧，并行编码和检测篮球。自动模式按空闲显存选择最多 4 张卡，少于 128 帧时只用单卡。指定卡号时，按 `CUDA_VISIBLE_DEVICES` 中的可见顺序编号。

打开 [本地工作台](http://127.0.0.1:16666)，在清晰帧点球员躯干和篮球中心，确认绿色覆盖整个人、黄色覆盖球后，点击 **追踪并剪辑**。两者可以分帧标记。

如果只选中一件衣服或一条腿，保持 **选中目标 +**，在同一帧未选中的躯干上再点一下。

界面和终端会显示当前模型、目标、已处理帧数、选中帧数与原片帧号。反向追踪时原片帧号递减，已处理帧数仍会增加。完成后界面显示总耗时和平均处理帧率。

## 首次配置

需要 uv、支持 CUDA 12.8 的 NVIDIA 驱动、FFmpeg 和 ffprobe。uv 按 `.python-version` 和 `uv.lock` 创建 Python 3.12 环境并安装 PyTorch 和本地 SAM 3。

```bash
git submodule update --init third_party/sam3 third_party/dinov3
uv sync --locked
```

权重放在 `checkpoints/`，可从 ModelScope 下载。程序使用本地文件，不会在启动时下载模型。

- [SAM 3](https://modelscope.cn/models/facebook/sam3) 的 `sam3.pt` 用于点选预览、双向视频追踪和篮球全图检测。每张工作卡缓存自己的模型与文本特征。
- [DINOv3 ViT-S/16](https://modelscope.cn/models/ciqiangxu/DINOv3) 的 `dinov3_vits16_pretrain_lvd1689m-08c60483.pth` 保存为 `dinov3_vits16.pth` 后自动启用外观核验。缺少此文件时，只运行 SAM 3。

## 追踪与剪辑

1. SAM 3 每帧只做一次整图编码，球员追踪和篮球检测共享特征。手动点球时会额外分割点击处的小图。最近 8 个标记帧的特征和掩码可用于补点和启动剪辑。球员从每个镜头的首次标记帧双向追踪，补标会重新初始化球员。切镜后需要重新标记球员。
2. 每帧按文本 `basketball` 搜索全图，手动点球提供外观参考和该帧的分割结果。球员通常每 10 帧、篮球每 5 帧做一次 DINOv3 核验。目标重现、位置或形状突变、低置信度或多个候选时立即核验，同帧合批处理。
3. 人、球均可见且置信度至少为 0.55 时，球心到球员外接框的距离小于框高的 18% 就算一次接近。30 FPS 下每 10 帧内至少 5 次接近就判为疑似持球。传球经过身边也可能触发。

**复查漏球**　无法确认时留空，下一帧照常检测，丢球不会触发额外搜索或重建追踪。界面列出全部缺球区间，按原片时间计算，连续超过 2 秒会额外提醒并排在前面。选择区间可跳到首帧，找到球重新出现的清晰帧，点 **回到原片补标此帧**，补标后重新运行。

## 输出

每次追踪完成后新建 `outputs/<视频名>_<日期>_<时间>_<微秒>/`，追踪时并行生成完整回放，再按持球区间裁剪。重复运行会保留上次结果。

| 文件 | 保存逻辑 |
| --- | --- |
| `debug_tracking.mp4` | 每次都生成，即使没有持球片段。每个解码帧对应一帧，按平均帧率无声播放。绿色标球员，黄色标篮球，底部显示帧号、原片时间、中心坐标和检测状态。 |
| `attack_001.mp4` 等 | 仅在检测到疑似持球时生成。每段前后分别多留 1 秒和 1.8 秒，同镜头内重叠区间合并。从原片裁剪，保留已有音轨，不带标记。 |

标注按原视频自动保存到 `outputs/annotations/`。第二页只收录 `attack_*` 片段，手动生成的集锦保存在 `outputs/stitched_<时间戳>.mp4`。视频分块解码，掩码保存在内存中，不写临时图片。优先使用 NVENC 编码，不可用时使用 libx264。

## scripts 模块

[run.py](run.py) 启动完整工作台，运行 `uv run python stitch_ui.py` 可单独启动拼接页。

| 文件 | 职责 |
| --- | --- |
| [ui.py](scripts/ui.py) | 视频选择、点选标注、逐帧回放与补标跳转 |
| [annotations.py](scripts/annotations.py) | 校验、保存和恢复每个视频的提示点 |
| [pipeline.py](scripts/pipeline.py) | 串联解码、追踪、回放导出和裁剪，创建结果目录 |
| [video.py](scripts/video.py) | 读取视频与时间戳、检测切镜、绘制标记、调用 FFmpeg 裁剪 |
| [encoder.py](scripts/encoder.py) | 自动选卡、分批共享图像编码、篮球文本检测 |
| [sam3.py](scripts/sam3.py) | 点选分割、球员双向追踪、提取人球掩码 |
| [tracking.py](scripts/tracking.py) | 可选的 DINOv3 外观核验，结合颜色和形状判断篮球 |
| [replay.py](scripts/replay.py) | 逐帧叠加分割轮廓、位置和状态，编码完整回放 |
| [rules.py](scripts/rules.py) | 根据人球距离和持续时间判断持球，扩展、合并片段 |
| [stitch_ui.py](scripts/stitch_ui.py) | 片段库、预览、选片和排序 |
| [stitch.py](scripts/stitch.py) | 查找片段，统一画面和音频格式，按顺序拼接 |
| [models.py](scripts/models.py) | 定义视频信息、逐帧追踪结果、片段区间和目标颜色 |
| [theme.py](scripts/theme.py) | 两个页面的主题和公共样式 |
| [network.py](scripts/network.py) | 让 Gradio 访问本机服务时绕过代理 |
| [`__init__.py`](scripts/__init__.py) | 导出 `VideoInfo`、`TrackPoint` 和 `Clip` 三个公共类型 |
