import json
import pandas as pd

with open("data/pusht_eval_output/eval_log.json", "r") as f:
    data = json.load(f)
# 筛选测试集指标
test_metrics = {k: v for k, v in data.items() if k.startswith("test/sim_max_reward")}
df = pd.DataFrame(list(test_metrics.items()), columns=["样本ID", "得分"])
df.to_csv("data/pusht_eval_output/eval_results.csv", index=False)
print("指标已导出到 eval_results.csv")