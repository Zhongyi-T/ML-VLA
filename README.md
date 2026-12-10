# ML-VLA

B类课程项目：Qwen3VL-GR00T发布模型复现、Bridge动作头微调与SimplerEnv闭环评测。

## 期末交付

- [工作补全与结果核查](final_submission/01_工作补全与结果.md)
- [PPT制作素材与视频索引](final_submission/02_PPT制作素材与视频索引.md)
- [期末Report报告](final_submission/03_期末Report报告.md)

| 模型 | T1：勺子放毛巾 | T2：茄子放篮子 | 两任务平均 |
|---|---:|---:|---:|
| Base | 6/10（60%） | 10/10（100%） | 80% |
| Final：动作头微调 | 8/10（80%） | 10/10（100%） | 90% |

[逐次评测结果](ml-vla-work/runs/formal_eval_b/episodes.csv) · [40个正式视频](ml-vla-work/runs/formal_eval_b/videos) · [训练总结](ml-vla-work/runs/finetune_action_head/train_summary.json)

微调冻结Qwen骨干、训练动作头，并非LoRA。900/100条轨迹划分后，过滤空指令实际参与采样的轨迹为644/64条。训练400步，Final按固定验证样本loss选择；统计口径与结果边界见报告。

## 目录

- `final_submission/`：三份文档和配套曲线、视频关键帧。
- `ml-vla-work/scripts/`：实际使用的训练、推理服务与评测入口。
- `ml-vla-work/runs/`：小型配置、日志、划分清单、样本、CSV与视频，不含权重。
- `ml-vla-work/models/`：只保留公开模型说明与下载版本记录，不含模型数据。
- `ml-vla-work/experiment_manifest.json`：依赖代码版本及未上传权重的文件信息。
- 根目录`setup_part*.sh`、`run_finetune.sh`、`run_formal_eval.sh`：原机器执行入口。

## 运行记录说明

原始脚本、配置与日志使用`/workspace/...`路径，当前整理环境使用`/home/xiejinyang/guest-workspace/`。本次提交是既有实验材料归档，没有新增训练、优化、重新评测或迁移后启动验证。上游StarVLA与SimplerEnv代码依赖固定commit，不将第三方仓库或Conda环境整份复制进Git。

模型权重、原始训练数据、下载缓存和历史ZIP未提交；文档中的权重路径用于定位原运行目录，并不表示GitHub提供权重下载。MP4是版本化仓库文件，PPT素材文档提供相对链接，可在GitHub查看或下载后插入PPT。

原有资料：[模型与运行手册](ML-VLA-操作手册.md)、[数据下载说明](data_load_README.md)。
