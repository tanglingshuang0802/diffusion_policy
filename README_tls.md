## Diffusion Policy复现
### 本项目已实现软件方面的复现
请通过conda 复刻环境：
```console
$ conda env create -f environment.yml
$ conda activate robodiff
```
### 一键查看结果：
运行以下命令即可查看测试指标（Push-T任务）：
```console
$ python eval.py --checkpoint data/0550-test_mean_score=0.969.ckpt
```
### 复现说明
已将 Table V 中的关键指标复现，结果保存在 data/pusht_eval_output 目录下，包含 eval_results.csv。