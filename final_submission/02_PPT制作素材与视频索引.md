# ML-VLA B 类：PPT 制作素材与视频索引

用途：供组员直接制作 PPT。本文是素材及讲解稿，不是 PPT 文件。全部数字来自现有实验；不含新增实验或优化计划。统计整理日期：2026-12-10。

## 1. 统一标题与核心结论

**推荐标题：基于 Qwen3VL-GR00T 的机器人操作复现与动作头微调**

副标题：Bridge 数据上的轻量微调与 SimplerEnv 双任务闭环评测。

可直接放在摘要页的文字：

> 本项目复现 StarVLA 的 Qwen3VL-GR00T 预训练策略，在 Bridge 轨迹子集上冻结视觉语言骨干、微调动作头。完成 Base/Final、T1/T2 共 40 次正式闭环评测，T1 成功率从 60% 到 80%，T2 均为 100%，两任务平均从 80% 到 90%。训练更新参数占总参数 3.51%。

统一表述：**“动作头微调”**。不要写成 LoRA、从零训练、全参数微调或原创 VLA 架构。平均提高 10 个百分点；不表述为“证明稳定提高 10%”。

## 2. 逐页内容与讲解要点

| 页 | 页面标题 | 可直接采用的内容 | 图/证据 |
|---|---|---|---|
| 1 | 项目任务与结果 | WidowX 机器人完成 T1 勺子放毛巾、T2 茄子放篮子；目标是复现并比较微调前后 | T1/T2 视频首帧；摘要数字 |
| 2 | 基模为何这样选 | 官方配套 WidowX/Bridge；图像+语言到连续动作；已有固定版本加载与 SimplerEnv 接口，能做受控复现 | 第 3 节模型卡片及官方链接 |
| 3 | 模型结构 | 单视角 RGB+语言 → 冻结 Qwen3-VL → 条件特征 → 可训练 Flow-matching DiT 动作头 → 16×7 动作 → 官方 adapter → 仿真 | 第 3 节结构图 |
| 4 | 数据集与训练数据设计 | Bridge chunk-000 前 1000 条；轨迹级 seed42、900/100；空指令过滤后 644/64 条有效轨迹，21981/2201 步 | 第 4 节数据表、真实样本图 |
| 5 | 微调与训练方案 | 冻结骨干、训练动作头；有效 batch16、400 更新步、AdamW、lr3e-5、40 步 warmup；验证 loss 选 Final | 第 5 节参数表 |
| 6 | 训练证据 | 骨干无梯度、动作头有梯度；验证 loss 0.2813→0.1870，下降 33.53%；最佳训练 checkpoint 为 step400 | `assets/loss_curves.png` |
| 7 | 正式评测协议 | 2模型×2任务×10次；dev0、formal1～10；环境种子 T1=1001～1010、T2=2001～2010；5Hz、120步 | 协议 JSON、任务参数表 |
| 8 | 定量结果 | Base：T1 6/10、T2 10/10；Final：T1 8/10、T2 10/10；平均80%→90% | `assets/success_rates.png`、结果表 |
| 9 | 定性案例 | 同一初始状态 ep04：Base 未完成、Final 成功；ep03：两者仍失败；展示运动过程而非只报数字 | 第 7 节的 4 个 T1 视频/关键帧 |
| 10 | 执行效率 | 参数更新3.51%；循环2.079h；峰值张量显存13.02GB；含验证保存0.855样本/s；评测时间单列 | 第 8 节效率表 |
| 11 | 工作贡献与结果边界 | 工程复现、动作头适配、隔离划分与统计、种子协议、40次证据链；10次测试规模小；Base与Final统计不同 | 第 9 节答辩口径 |
| 12 | 结论与材料 | 完成基模闭环、实际微调及双任务对比；T1本次改善、T2维持；展示代码、结果、视频索引 | 第 10 节原始材料链接 |

页数是制作安排，不代表老师规定页数。若合并页面，保留模型、数据、训练、实验、效率这五部分。

## 3. 模型素材

| 项目 | 具体内容 |
|---|---|
| VLA | `StarVLA/Qwen3VL-GR00T-Bridge-RT-1` |
| Base checkpoint | `steps_20000_pytorch_model.pt`，公开预训练第 20,000 步权重 |
| 基础 VLM | `Qwen/Qwen3-VL-4B-Instruct` |
| 框架 | StarVLA `QwenGR00T` |
| 动作头 | Flow-matching DiT-B；本地配置 16 层 |
| 输入 | 单视角 RGB，经处理为224×224；自然语言指令；不输入机器人state |
| 输出 | 未来16步，每步7维：末端平移3、旋转3、夹爪1 |
| 推理去噪 | 4步；与训练的 flow 重复采样次数是不同概念 |
| 动作统计 | `oxe_bridge`；由服务端反归一化，随后用官方 adapter 执行 |
| 定位 | 复现现有基模，做动作头微调；不声称从零重现原作者预训练 |

```mermaid
flowchart LR
    A[单视角 RGB + 自然语言] --> B[Qwen3-VL-4B 骨干：冻结]
    B --> C[多模态条件特征]
    C --> D[Flow-matching DiT 动作头：训练]
    D --> E[16 × 7 连续动作]
    E --> F[反归一化 + 官方 Adapter]
    F --> G[SimplerEnv WidowX]
    G --> A
```

选型理由：Bridge 与 WidowX 操作域相匹配，已有动作与仿真接口，可固定代码/权重版本；冻结大骨干保留现成表示能力，把更新集中在控制模块。这是本项目的设计依据，不是与其他模型做过横向对比的结论。

官方固定版说明：[StarVLA SimplerEnv 文档](https://github.com/starVLA/starVLA/blob/3422b9f2387b6f682cf02802904a77b23ab13afd/examples/SimplerEnv/README.md)。

模型来源：[固定模型仓库](https://huggingface.co/StarVLA/Qwen3VL-GR00T-Bridge-RT-1/tree/8ddb8116d5bd2953931619cfa9d60f278aeebceb)；基础 VLM：[Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17)。

## 4. 数据集素材

来源：[Bridge LeRobot 固定版本](https://huggingface.co/datasets/IPEC-COMMUNITY/bridge_orig_lerobot/tree/0e9d76d07e9df3ea3eba257b2520d4913833fad2)。使用 LeRobot v2.0，WidowX、5 FPS、image_0 单视角。Base 原始训练含 Bridge/RT-1，本项目新增微调只用 Bridge，不另训练 RT-1。

| 项目 | Train | Val |
|---|---:|---:|
| 划分轨迹 | 900 | 100 |
| 原始帧 | 32,368 | 3,659 |
| 空指令轨迹 | 256 | 36 |
| 有效语言轨迹 | 644 | 64 |
| 有效采样步 | 21,981 | 2,201 |

- 先按完整轨迹划分，避免同一轨迹的相邻帧跨集合；seed=42、交集=0。
- 固定使用前1000条，不称作全量或随机抽取1000条。
- 训练视图生成统计，验证复用训练统计；Base 原始统计不覆盖。
- 验证评分使用固定120样本，不称作全部验证轨迹评分。
- 542种非空指令；包含 spoon/eggplant/towel/basket 子串的轨迹分别36/7/28/8条，关键词可重叠，不作为精确任务分布。

样本图可直接插入 PPT：[episode0 图像](../ml-vla-work/runs/data_report/sample_ep0_frame0.png)。对应文字：`put small spoon from basket to tray`；26帧；原动作26×7，模型监督16×7；8维原state不送入模型。

## 5. 微调参数与训练曲线

| 参数 | 值 |
|---|---|
| 冻结/训练 | `qwen_vl_interface` / `action_model` |
| 更新参数/总参数 | 161,472,775 / 4,599,288,583，3.51% |
| 优化器 | AdamW；betas=(0.9,0.95)、eps=1e-8、weight_decay=1e-8 |
| batch/累积/有效batch | 4 / 4 / 16 |
| 更新步 | 400 |
| 学习率 | 峰值3e-5、最低5e-6；warmup40、余弦衰减 |
| 梯度裁剪 | 最大范数1.0 |
| flow训练重复数 | 4 |
| 验证与选择 | 每100步；固定30 batch×4；100/200/300/400中最低验证loss |
| 最终选择 | step400，val_loss=0.187003 |

训练图片：[训练/验证曲线](assets/loss_curves.png)。验证表：0步0.281314；100步0.200686；200步0.194313；300步0.189371；400步0.187003。

## 6. 评测协议和结果

| 配置 | T1 | T2 |
|---|---|---|
| 任务 | 勺子放毛巾 | 茄子放篮子 |
| 环境 | `PutSpoonOnTableClothInScene-v0` | `PutEggplantInBasketScene-v0` |
| robot | `widowx` | `widowx_sink_camera_setup` |
| scene | `bridge_table_1_v1` | `bridge_table_1_v2` |
| robot初始xy | (0.147,0.028) | (0.127,0.060) |
| 环境seed | 1001～1010 | 2001～2010 |

共用：模型进程seed42、episode1～10、四元数[0,0,0,1]、control5Hz、sim500Hz、上限120步。Base与Final分进程加载。最终一步原生success作为结果；40个episode均120步、无记录异常、有视频。

| 模型 | T1 | T2 | 平均 |
|---|---:|---:|---:|
| Base | 6/10（60%） | 10/10（100%） | 80% |
| Final | 8/10（80%） | 10/10（100%） | 90% |

结果图：[成功率与95% Wilson区间](assets/success_rates.png)。讲解：T1改善发生在ep04、07；ep03、05仍失败；没有观察到成功转失败。T2全部持平。T1配对精确检验p=0.50，不能声称统计显著。

## 7. 视频地址与展示方式

下面均为**本地相对链接，不是已上传公网的视频地址**。整个 `final_submission` 与相邻 `ml-vla-work` 一起保留时可定位；制作 PPT 时直接从以下路径插入 MP4，图表与关键帧在本文件夹 `assets/`。每段121帧、5FPS，约24.2秒，采样时间覆盖至24.0秒。

视频根目录：`../ml-vla-work/runs/formal_eval_b/videos/`。

| 用途 | 视频 | 观察重点 |
|---|---|---|
| 同状态微调前 | [Base T1 ep04 失败](../ml-vla-work/runs/formal_eval_b/videos/Base_T1_ep04_fail.mp4) | 末段夹爪仍接近勺子，未完成 |
| 同状态微调后 | [Final T1 ep04 成功](../ml-vla-work/runs/formal_eval_b/videos/Final_T1_ep04_success.mp4) | 中后段释放并退离，环境判成功 |
| 保留失败案例 | [Base T1 ep03 失败](../ml-vla-work/runs/formal_eval_b/videos/Base_T1_ep03_fail.mp4) | 已释放，最终物体位置靠近毛巾边缘 |
| 保留失败案例 | [Final T1 ep03 失败](../ml-vla-work/runs/formal_eval_b/videos/Final_T1_ep03_fail.mp4) | 末段仍在接近和移动物体 |
| 第二个改善样本 | [Base T1 ep07](../ml-vla-work/runs/formal_eval_b/videos/Base_T1_ep07_fail.mp4)、[Final T1 ep07](../ml-vla-work/runs/formal_eval_b/videos/Final_T1_ep07_success.mp4) | CSV确认失败→成功；具体运动不在本次抽帧分析中 |
| T2动作演示 | [Final T2 ep01 成功](../ml-vla-work/runs/formal_eval_b/videos/Final_T2_ep01_success.mp4) | 抓取、搬运、释放、退离 |
| T2 Base对照 | [Base T2 ep01 成功](../ml-vla-work/runs/formal_eval_b/videos/Base_T2_ep01_success.mp4) | 作为同状态基模视频，结果成功 |

PPT 图片素材：

- [Base ep04六帧](assets/Base_T1_ep04_fail.jpg)、[Final ep04六帧](assets/Final_T1_ep04_success.jpg)。
- [Base ep03六帧](assets/Base_T1_ep03_fail.jpg)、[Final ep03六帧](assets/Final_T1_ep03_fail.jpg)。
- [Final T2 ep01六帧](assets/Final_T2_ep01_success.jpg)。

完整40个视频的文件名在 [episodes.csv](../ml-vla-work/runs/formal_eval_b/episodes.csv) 的 `video_file` 列。该列相对于 `runs/formal_eval_b/`，不要相对于 PPT 文件拼接。

## 8. 效率素材

| 项目 | 数值 |
|---|---:|
| 历史训练GPU | 单设备 Tesla V100-PCIE-32GB |
| 训练循环时长（含验证/保存） | 7482.7秒，2.079小时 |
| 峰值张量显存 | 13.02 GB，PyTorch allocated，十进制 |
| 平均更新耗时 | 18.71秒 |
| 平均训练呈现速率 | 0.855样本/秒，含验证和保存 |
| step40～100区间 | 16.70秒/更新，0.958样本/秒 |
| 权重大小 | 完整10.300GB；动作头0.646GB |
| Base T1/T2 端到端均值 | 328.85秒 / 153.05秒 |
| Final T1/T2 端到端均值 | 149.31秒 / 149.09秒 |

口播必须说明：Base T1存在明显耗时变化，前9次341.4～350.6秒、最后一次153.5秒；没有完成公平纯推理计时，因此**不能把耗时差归因于微调加速**。5Hz是控制参数，不代表墙钟达到实时执行。训练时长也不含此前加载与预取。参数更新少不等于已实测相对全参数训练节约同等比例时间。

## 9. 答辩统一口径

| 可能的问题 | 基于现有证据的回答 |
|---|---|
| 做了什么改进/创新？ | 工程复现与训练方案适配：轨迹隔离、训练侧统计复用、冻结骨干微调动作头、显式种子闭环评测与逐次证据。没有提出新架构。 |
| 真的训练了吗？ | 400步日志、非零动作头梯度、固定验证loss下降、保存权重及独立加载记录均在。 |
| 是LoRA吗？ | 不是；直接更新动作头参数，骨干冻结。 |
| 为什么T2没提高？ | 本次Base已经10/10，10次测试中没有可观察的成功率提升空间；不推断为所有场景100%。 |
| 能证明只靠权重提升吗？ | 不能。Final匹配训练侧统计，Base用官方统计，结果反映完整策略管线。 |
| 验证集从未见过吗？ | 本次训练与验证轨迹不重合；Base曾用Bridge预训练，不能保证相对原始预训练完全未见。 |
| 为什么还展示失败？ | ep03/05说明任务仍可能失败；成功率统计和视频证据共同界定能力。 |
| 是否做了额外调参/消融？ | 没有；本项目结果为Base对比单一动作头微调方案，以及训练中不同步数的验证记录。 |

## 10. 文件与权重索引

| 材料 | 地址 |
|---|---|
| 正式报告 | [03_期末Report报告.md](03_期末Report报告.md) |
| 分析核查 | [01_工作补全与结果.md](01_工作补全与结果.md) |
| 训练脚本 | [train_action_head.py](../ml-vla-work/scripts/train_action_head.py) |
| 评测脚本 | [evaluate.py](../ml-vla-work/scripts/evaluate.py) |
| 带种子服务 | [serve_seeded_policy.py](../ml-vla-work/scripts/serve_seeded_policy.py) |
| 完整Final权重 | `../ml-vla-work/runs/finetune_action_head/checkpoints/final_pytorch_model.pt`（原运行目录文件，未纳入Git） |
| 动作头权重 | `../ml-vla-work/runs/finetune_action_head/checkpoints/final_action_head_only.pt`（原运行目录文件，未纳入Git） |
| Final配置/统计 | [config.yaml](../ml-vla-work/runs/finetune_action_head/config.yaml)、[dataset_statistics.json](../ml-vla-work/runs/finetune_action_head/dataset_statistics.json) |
| 训练结果 | [train_summary.json](../ml-vla-work/runs/finetune_action_head/train_summary.json)、[train_log.txt](../ml-vla-work/runs/finetune_action_head/train_log.txt) |
| 正式汇总/逐次结果 | [results.csv](../ml-vla-work/runs/formal_eval_b/results.csv)、[episodes.csv](../ml-vla-work/runs/formal_eval_b/episodes.csv) |
| 协议 | [eval_init_states.json](../ml-vla-work/runs/formal_eval_b/eval_init_states.json) |
| 数据清单 | [train](../ml-vla-work/runs/splits/train_episodes.json)、[val](../ml-vla-work/runs/splits/val_episodes.json) |
| 环境冻结 | [star-env.freeze.txt](../ml-vla-work/runs/star-env.freeze.txt)、[sim-env.freeze.txt](../ml-vla-work/runs/sim-env.freeze.txt) |
| 历史打包 | `../final_deliverables.zip`（原运行目录文件，未纳入Git），未含大权重及全部辅助材料 |

当前工作区根目录：`/home/xiejinyang/guest-workspace`。历史脚本中的`/workspace/...`是原运行路径，本次未重新执行。PPT文件由组员制作；团队成员姓名、学号和实际分工由本人填写，不虚构。


> Git交付说明：本文及图表、40个正式视频、运行脚本和小型结果已提交。模型权重、原始训练数据、环境目录及历史ZIP不纳入Git；文中历史绝对路径保留为运行记录。
