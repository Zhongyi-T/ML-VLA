# 基于 Qwen3VL-GR00T 的机器人操作复现与动作头微调

**课程期末项目报告 · B 类**  
**任务：T1 勺子放毛巾；T2 茄子放篮子**  
实验记录：2026-11-25 至 2026-11-29；报告整理：2026-12-10。作者、学号及组员分工以提交者真实信息为准。

## 摘要

本项目以 StarVLA 的 Qwen3VL-GR00T-Bridge-RT-1 为基模，完成模型加载、数据准备、动作头微调与 SimplerEnv 闭环评测。模型将单视角图像和自然语言指令映射为连续动作序列。训练使用 Bridge LeRobot 数据集的前1000条完整轨迹，以固定种子按900/100划分训练和验证视图；空指令过滤后，实际采样包含644条训练轨迹、64条验证轨迹。微调冻结Qwen视觉语言骨干，仅更新约1.61亿个动作头参数，占总参数3.51%，训练400个优化器更新步。固定验证样本的平均动作损失从0.281314降至0.187003，选择第400步为Final。正式评测对Base与Final在两个任务各运行10次，共40次，保留逐次结果、日志、环境种子和视频。T1成功率由60%提高至80%，T2均为100%，两任务平均由80%提高至90%。本报告同时给出小样本统计、关键帧观察及效率口径；结果反映本次有限初始状态下的完整微调策略，不宣称新算法或统计显著的普遍提升。

**关键词：** Vision-Language-Action；StarVLA；Bridge；动作头微调；SimplerEnv。

## 1. 任务定义与项目范围

B类实验包含两个WidowX拾取放置任务：T1将勺子放到毛巾上，T2将茄子放入篮子。每个控制时刻，策略接收图像及任务语言，经动作生成和适配后驱动机器人，再获取新的图像，形成闭环。

项目目标是在固定基模与仿真版本下完成可追溯复现，并比较预训练Base与微调Final的实际任务成功率。复现范围是发布checkpoint的加载、动作接口、训练适配和闭环评测，不包括重新训练原作者的全部预训练过程。本项目未改动模型结构，也没有实现LoRA；采用的fine-tune方法是冻结骨干、直接更新动作头。

本文覆盖模型与训练方案、训练数据设计、定量及定性分析、执行效率四方面。所有实验结论来自现有记录，报告整理阶段未新增训练或评测。

## 2. 基模选择与结构介绍

### 2.1 基模与选择依据

选用`StarVLA/Qwen3VL-GR00T-Bridge-RT-1`的`steps_20000_pytorch_model.pt`，基础VLM为`Qwen/Qwen3-VL-4B-Instruct`，加载框架为StarVLA的`QwenGR00T`。固定版本官方文档列出了该checkpoint及SimplerEnv服务端/仿真端运行路线，为固定版本复现提供了配套入口。[官方运行文档](https://github.com/starVLA/starVLA/blob/3422b9f2387b6f682cf02802904a77b23ab13afd/examples/SimplerEnv/README.md)

选择理由是：本地模型卡与配置记录该模型具有Bridge/WidowX训练背景；任务需要的图像、自然语言和7维连续动作接口与项目相符；已有仿真adapter，能够在一致接口下比较微调前后结果。上述是适用性和工程可执行性的选择依据，并非本项目已经横向比较所有VLA后的排名结论。[本地模型说明](../ml-vla-work/models/Qwen3VL-GR00T-Bridge-RT-1/README.md)

权重名称中的RT-1表示原作者训练来源的一部分。本项目微调只用Bridge，没有单独训练RT-1模型，也未加入Fractal数据。

### 2.2 模型与闭环

```mermaid
flowchart LR
    I[单视角 RGB 与语言指令] --> V[Qwen3-VL-4B：冻结]
    V --> H[条件特征]
    H --> A[Flow-matching DiT-B：微调]
    A --> C[16步 × 7维动作序列]
    C --> N[匹配统计反归一化]
    N --> P[官方动作适配器]
    P --> S[SimplerEnv WidowX]
    S --> I
```

Qwen视觉语言骨干提供图像与语言条件特征；Flow-matching动作头生成连续动作序列。本地配置使用DiT-B动作模型、16层结构，推理积分步数为4。一次动作输出为16×7，包含末端平移、旋转及夹爪控制；动作由服务端按`oxe_bridge`统计反归一化，再由官方adapter转换后执行。16步输出不是对“每次直接开环执行16步”的声明，实际使用方式由adapter决定。

模型输入单视角224×224图像和自然语言，不输入机器人state。底层加载采用严格权重匹配；Final独立重载日志记录动作形状为`(1,16,7)`。本地源码显示该版本Qwen使用SDPA；骨干加载/前向涉及bfloat16配置，不将当前硬件对精度的支持推断为所有算子均原生加速。

### 2.3 版本与材料来源

| 对象 | 固定revision / commit |
|---|---|
| StarVLA | `3422b9f2387b6f682cf02802904a77b23ab13afd` |
| VLA权重 | `8ddb8116d5bd2953931619cfa9d60f278aeebceb` |
| Qwen基础VLM | `ebb281ec70b05090aa6165b016eac8ec08e71b17` |
| Bridge | `0e9d76d07e9df3ea3eba257b2520d4913833fad2` |
| SimplerEnv | `eddb5690749a1e34267807c0f7b5eede323918d7` |
| ManiSkill2子模块（评测协议记录） | `ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682` |

本次只读检查确认StarVLA和SimplerEnv当前HEAD与上表一致。模型与数据revision来自本地下载manifest和样本记录，子模块值来自既有评测协议。公开来源见文末参考资料。

## 3. 训练数据设计

### 3.1 子集与划分

使用`IPEC-COMMUNITY/bridge_orig_lerobot`的LeRobot v2.0数据，取`chunk-000`前1000条完整轨迹，共36,027帧，原数据5FPS。子集为固定前缀，不是全量Bridge，也不是在全量数据中随机抽取1000条。

以完整episode为划分单位，用seed=42构造900条训练和100条验证轨迹清单，交集为空。训练和验证各自建立元信息与数据文件链接视图，加载入口确实指向对应视图，而非仅生成清单却继续读取全量数据。按轨迹划分避免相邻帧跨集合造成直接泄漏。

加载器跳过空指令轨迹，重新统计如下：

| 集合 | 划分轨迹 | 原始帧 | 空指令轨迹 | 有效语言轨迹 | 有效采样步 |
|---|---:|---:|---:|---:|---:|
| 训练 | 900 | 32,368 | 256 | 644 | 21,981 |
| 验证 | 100 | 3,659 | 36 | 64 | 2,201 |

有效采样步与训练日志的`Total steps`一致。元数据共有542种不同非空指令；按子串匹配，包含spoon、eggplant、towel、basket的轨迹分别36、7、28、8条。这些统计可重叠，体现物体和场景词汇覆盖，不能等同于严格标注的T1/T2训练样本数。空指令过滤也不等于全面语义清洗，数据中非空指令的质量仍存在差异。

### 3.2 样本接口与归一化

| 模态 | 数据/模型约定 |
|---|---|
| 图像 | image_0单视角；真实检查样本256×256，模型处理为224×224 |
| 语言 | 轨迹任务指令 |
| 动作 | 每步7维末端增量动作，训练目标为未来16×7序列 |
| state | 原数据8维；`include_state=false`，不输入模型 |
| 归一化 | 官方Bridge transform；连续动作q99、夹爪binary |
| 推理统计key | `oxe_bridge` |

真实检查样本为episode0，指令为`put small spoon from basket to tray`，长度26帧，原动作矩阵26×7、state矩阵26×8。动作范围和前3步数值保存在[样本记录](../ml-vla-work/runs/data_report/sample_inspection.json)。

![真实数据样本](../ml-vla-work/runs/data_report/sample_ep0_frame0.png)

训练视图生成统计文件，再复制给验证视图；Final保存自己的匹配统计，Base继续使用官方原始统计。本次验证轨迹不参与重新拟合训练统计。统计生成范围与空指令过滤后的有效采样范围是不同口径，本文不将其混同。

## 4. Fine-tune与训练方案

### 4.1 冻结策略与训练验证

完整加载Base后，将`qwen_vl_interface`参数设为不计算梯度，仅对`action_model`优化。此方案把参数更新集中在控制输出模块，保留现有视觉语言表示。总参数4,599,288,583，可训练参数161,472,775，占3.51%。这属于动作头微调，不能将“只训练少量模块”直接称为LoRA。

训练前执行真实batch的forward/backward，检查loss有限、骨干无梯度、动作头有非零有限梯度。记录显示该检查loss为0.48502，动作头244个参数张量获得梯度。历史独立加载检查中，Qwen相对Base的最大权重差为0，动作头最大差为0.00310，进一步支持冻结与更新范围符合预期。

### 4.2 超参数与Final选择

| 参数 | 设置 |
|---|---|
| seed | 42 |
| 单次batch/梯度累积 | 4 / 4，有效batch16 |
| 优化器更新步 | 400 |
| 优化器 | AdamW，betas=(0.9,0.95)，eps=1e-8 |
| 学习率 | 峰值3e-5，最低5e-6 |
| 调度 | warmup40步，随后余弦衰减 |
| weight decay / 梯度裁剪 | 1e-8 / 最大范数1.0 |
| 训练flow重复采样数 | 4，与推理积分步数含义不同 |
| 验证频率 | 每100步 |
| 验证样本 | 预取固定30batch×4，共120样本 |
| 选择规则 | 在已训练100、200、300、400步中选择最低固定验证loss |

验证固定噪声种子并保存/恢复随机状态，避免验证扰动训练随机序列。模型选择不使用正式仿真成功率。step0是Base参考，不是候选训练checkpoint；固定120样本并非对全部2201个有效验证采样步的遍历。

最终选择step400，保存完整模型、动作头单独状态、配置与统计文件。训练实际执行6400次样本呈现，不能称作6400条独立轨迹，也不能简单视为遍历若干整轮数据。

## 5. 实验协议

开发检查使用episode0，各任务一次，均成功。正式评测使用episode1～10，在运行前记录初始状态；Base与Final分别启动模型进程加载，同任务使用相同物体episode和环境reset seed。

| 参数 | T1 | T2 |
|---|---|---|
| 环境 | PutSpoonOnTableClothInScene-v0 | PutEggplantInBasketScene-v0 |
| robot | widowx | widowx_sink_camera_setup |
| scene | bridge_table_1_v1 | bridge_table_1_v2 |
| robot初始xy | (0.147,0.028) | (0.127,0.060) |
| 环境seed | 1001～1010 | 2001～2010 |

共同设置：四元数[0,0,0,1]、模型进程seed42、控制5Hz、仿真500Hz、最大120控制步、动作缩放1.0。正式评测为2模型×2任务×10次=40次。40条均记录120步，无异常字段，并有对应MP4。

成功判断采用最后一步环境原生`info['success']`，不是运行完成即成功，也不是对全程success做逻辑或。服务端在模型进程启动时设置随机种子，未逐episode重置扩散随机状态，因此环境初始状态配对不等于两模型每步扩散噪声完全匹配。

## 6. 实验结果与定量分析

### 6.1 训练结果

| 更新步 | 固定验证action loss |
|---:|---:|
| 0 | 0.281314 |
| 100 | 0.200686 |
| 200 | 0.194313 |
| 300 | 0.189371 |
| 400 | 0.187003 |

验证loss相对step0降低33.53%，在记录的验证节点上持续下降。训练曲线展示日志中近20次更新平均loss，验证曲线对应固定120样本。二者样本与估计方式不同，不能仅依据曲线相对高低判定泛化或过拟合。

![训练与验证曲线](assets/loss_curves.png)

### 6.2 任务成功率

定义任务成功率为成功episode数除以该任务评测次数；两任务平均为二者算术平均。本项目每项均10次，因此也等于同模型20次的总体成功比例。

| 模型 | T1 | T2 | 两任务平均 |
|---|---:|---:|---:|
| Base | 6/10（60%） | 10/10（100%） | 80% |
| Final | 8/10（80%） | 10/10（100%） | 90% |
| Final−Base | +20个百分点 | 0个百分点 | +10个百分点 |

T1的改善集中在episode4、7；episode3、5两者均失败，episode1、2、6、8、9、10两者均成功，没有观察到成功转失败。T2两模型在10个初始状态均成功，有限样本内已达到该表的上限，无法由此推断所有初始状态下均成功。

![正式成功率](assets/success_rates.png)

### 6.3 小样本解释与比较口径

每模型每任务只有10次，95% Wilson区间分别为：6/10对应31.3%～83.2%，8/10对应49.0%～94.3%，10/10对应72.2%～100%。T1配对不一致样本为两例改善、零例退化；双侧精确McNemar检验p=0.50。结果显示本次实验的成功率改善，但不足以宣称统计显著。固定10个状态的抽样代表性也有限，区间并不消除这一限制。

此外，Base保留官方统计，Final使用训练侧匹配统计；因此比较对象是两套完整策略管线，不能把所有差异严格归因为权重更新。step0离线验证也在训练侧统计构成的数据管线中进行。Bridge是Base训练来源之一，本次训练/验证隔离不代表验证样本相对于原始预训练从未出现过。

## 7. 视频定性分析

从已保存视频抽取frame0、24、48、72、96、120，对应0、4.8、9.6、14.4、19.2、24秒。抽帧用于描述可见行为，最终成功仍以环境记录为准。

### 7.1 同状态改善：T1 episode4

Base中，机器人接近并操作勺子，但末帧夹爪仍接近物体，环境判定失败。Final中后段可见夹爪张开并退离，物体位于毛巾附近/上方，环境判定成功。这对样本表明，是否完成释放与退离会影响完整任务结果；抽帧本身不证明内部表示或接触动力学发生了何种改变。

![Base T1 episode4](assets/Base_T1_ep04_fail.jpg)
![Final T1 episode4](assets/Final_T1_ep04_success.jpg)

[Base原视频](../ml-vla-work/runs/formal_eval_b/videos/Base_T1_ep04_fail.mp4) · [Final原视频](../ml-vla-work/runs/formal_eval_b/videos/Final_T1_ep04_success.mp4)

### 7.2 保留失败：T1 episode3

Base抽帧可见释放后勺子最终位于毛巾边缘附近，环境判失败；Final末段仍接近并移动勺子，同样未完成目标。两者相同的失败标签对应不同运动过程，因此任务成功率不能完整表达抓取、搬运和释放各阶段行为。

![Base T1 episode3](assets/Base_T1_ep03_fail.jpg)
![Final T1 episode3](assets/Final_T1_ep03_fail.jpg)

[Base原视频](../ml-vla-work/runs/formal_eval_b/videos/Base_T1_ep03_fail.mp4) · [Final原视频](../ml-vla-work/runs/formal_eval_b/videos/Final_T1_ep03_fail.mp4)

### 7.3 完整拾取放置：T2 episode1

Final视频可见夹取茄子、搬运到篮子位置、释放以及夹爪退离，最终环境成功。该案例展示完整闭环，不把一个样本的过程直接泛化为T2所有场景的行为。

![Final T2 episode1](assets/Final_T2_ep01_success.jpg)

[原视频](../ml-vla-work/runs/formal_eval_b/videos/Final_T2_ep01_success.mp4)

## 8. 执行效率分析

### 8.1 训练资源与存储

历史训练日志记录使用一个CUDA设备`Tesla V100-PCIE-32GB`。环境冻结文件记录PyTorch2.6.0+cu124、Transformers4.57.0，仿真环境SAPIEN2.2.2。当前主机具有两张卡不作为历史双卡训练证据。

| 指标 | 结果 | 统计定义 |
|---|---:|---|
| 更新参数比例 | 3.51% | 161,472,775 / 4,599,288,583 |
| 训练循环时长 | 7482.7秒（2.079小时） | 包含循环内验证、保存，不含循环前加载、预取和初始验证 |
| 峰值张量显存 | 13.02GB | PyTorch max_memory_allocated / 1e9，非nvidia-smi整进程占用 |
| 平均更新时间 | 18.71秒 | 循环时长 / 400 |
| 平均样本速率 | 0.855样本/秒 | 400×16 / 循环时长，含验证保存 |
| 稳态区间更新时间 | 16.70秒 | step40至100的60次更新耗时1002.2秒 |
| 稳态区间样本速率 | 0.958样本/秒 | 有效batch16 / 16.70秒 |
| 完整Final文件 | 10.300GB | 实际10,299,785,654字节 |
| 动作头文件 | 0.646GB | 实际645,974,854字节 |

动作头文件较小，但不是独立模型，加载仍需对应Base、配置及统计文件。没有全参数训练基准，故参数更新比例不能直接换算成训练时间或显存节约比例。

### 8.2 闭环端到端耗时

从正式日志提取40次episode耗时，按组计算样本均值和标准差：

| 组别 | 次数 | 均值±标准差（秒） | 最小～最大（秒） |
|---|---:|---:|---:|
| Base T1 | 10 | 328.85±61.67 | 153.5～350.6 |
| Base T2 | 10 | 153.05±0.49 | 152.8～154.4 |
| Final T1 | 10 | 149.31±0.71 | 148.9～151.3 |
| Final T2 | 10 | 149.09±0.11 | 149.0～149.3 |

计时涵盖环境建立、reset、策略通信、推理、仿真、渲染、视频写入和环境关闭，不包含此前模型服务器启动，因此不是纯推理延迟。

Base T1前9次为341.4～350.6秒，第10次153.5秒，显示同组内部存在明显运行时变化；日志不能确定原因，不将其归因于模型或微调。5Hz×120步对应24秒仿真过程，而墙钟耗时更长，不能把5Hz写成已实测实时推理频率。本项目没有单独测量纯模型延迟、能耗或每秒推理次数。

## 9. 实现贡献、证据与结果边界

本项目的主要工作是：固定代码与模型版本并完成严格加载；建立数据视图并在真实训练入口应用轨迹划分；冻结骨干、检查梯度并训练动作头；管理训练侧统计与Final匹配文件；记录环境reset种子并完成可追溯的40次对比；保存成功、失败视频及逐次结果。

这些属于工程复现、数据管线和训练方案适配。未提出新网络结构、损失函数或LoRA方法；未开展独立超参数消融、全参数训练对照或跨模型横向评测。不同训练步的验证loss是训练过程记录，不能替代这些未实施的对照。

结果边界包括固定前1000条数据的代表性、空指令和语言质量差异、验证样本量有限、Base预训练与Bridge可能重合、两模型匹配统计不同以及非逐episode扩散RNG配对。本报告据此限定结论，不外推为通用机器人性能。

## 10. 结论

本项目完成了Qwen3VL-GR00T发布模型的闭环复现、实际动作头微调和B类双任务正式对比。冻结骨干、仅更新3.51%参数的方案在400步后降低了固定验证样本的动作损失；本次评测中T1成功率由60%到80%，T2维持100%，两任务平均由80%到90%。配对结果与视频说明部分初始状态的任务完成行为得到改善，也保留了微调后仍失败的案例。结论限于既有40次测试和完整策略管线，未将观察到的改善解释为统计显著或普遍有效。

## 附录A：原始材料索引与复现记录

| 材料 | 本地链接 |
|---|---|
| 训练实现 | [train_action_head.py](../ml-vla-work/scripts/train_action_head.py) |
| 正式评测实现 | [evaluate.py](../ml-vla-work/scripts/evaluate.py) |
| 固定种子服务 | [serve_seeded_policy.py](../ml-vla-work/scripts/serve_seeded_policy.py) |
| 训练日志与指标 | [train_log.txt](../ml-vla-work/runs/finetune_action_head/train_log.txt)、[train_metrics.jsonl](../ml-vla-work/runs/finetune_action_head/train_metrics.jsonl) |
| 训练总结 | [train_summary.json](../ml-vla-work/runs/finetune_action_head/train_summary.json) |
| 逐次/汇总结果 | [episodes.csv](../ml-vla-work/runs/formal_eval_b/episodes.csv)、[results.csv](../ml-vla-work/runs/formal_eval_b/results.csv) |
| 正式日志与状态协议 | [formal_eval.log](../ml-vla-work/runs/formal_eval_b/formal_eval.log)、[eval_init_states.json](../ml-vla-work/runs/formal_eval_b/eval_init_states.json) |
| 完整权重 | `../ml-vla-work/runs/finetune_action_head/checkpoints/final_pytorch_model.pt`（原运行目录文件，未纳入Git） |
| 动作头权重 | `../ml-vla-work/runs/finetune_action_head/checkpoints/final_action_head_only.pt`（原运行目录文件，未纳入Git） |
| Final配套配置/统计 | [config.yaml](../ml-vla-work/runs/finetune_action_head/config.yaml)、[dataset_statistics.json](../ml-vla-work/runs/finetune_action_head/dataset_statistics.json) |
| 轨迹划分 | [训练清单](../ml-vla-work/runs/splits/train_episodes.json)、[验证清单](../ml-vla-work/runs/splits/val_episodes.json) |
| 环境记录 | [Star环境](../ml-vla-work/runs/star-env.freeze.txt)、[仿真环境](../ml-vla-work/runs/sim-env.freeze.txt) |

视频为本地文件而非公网链接，完整40个文件名见CSV的`video_file`列，目录为`ml-vla-work/runs/formal_eval_b/videos/`。历史训练入口为`run_finetune.sh`，评测入口为`run_formal_eval.sh`；脚本、配置和Base软链接仍包含原运行机器的`/workspace/...`绝对路径，当前目录为`/home/xiejinyang/guest-workspace/`。本报告记录历史执行结果，没有在迁移后的目录重新验证启动，也未改写原始证据。已有`final_deliverables.zip`不包含大权重及全部辅助材料，其内容不等于本表的全部文件。

## 参考资料

1. [StarVLA固定版SimplerEnv说明](https://github.com/starVLA/starVLA/blob/3422b9f2387b6f682cf02802904a77b23ab13afd/examples/SimplerEnv/README.md)。
2. [Qwen3VL-GR00T-Bridge-RT-1固定模型仓库](https://huggingface.co/StarVLA/Qwen3VL-GR00T-Bridge-RT-1/tree/8ddb8116d5bd2953931619cfa9d60f278aeebceb)；模型细节结合本地下载说明、配置与源码核对。
3. [Qwen3-VL-4B-Instruct固定仓库](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17)。
4. [Bridge LeRobot固定数据仓库](https://huggingface.co/datasets/IPEC-COMMUNITY/bridge_orig_lerobot/tree/0e9d76d07e9df3ea3eba257b2520d4913833fad2)；本地下载与样本记录为本项目使用版本依据。
5. [SimplerEnv固定版本](https://github.com/simpler-env/SimplerEnv/tree/eddb5690749a1e34267807c0f7b5eede323918d7)。
6. 本项目原始训练、评测、划分和样本记录，见附录A。实验成功率均从本地逐次结果计算，未引用模型卡分数作为本项目成绩。


> Git交付说明：本文及图表、40个正式视频、运行脚本和小型结果已提交。模型权重、原始训练数据、环境目录及历史ZIP不纳入Git；文中历史绝对路径保留为运行记录。
