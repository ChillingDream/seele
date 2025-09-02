import wandb
import pandas as pd

# === 配置参数 ===
ENTITY = "chilling-peking-university"               # WandB 用户名或团队名
PROJECT = "jinmanmath_qwen2.5_1.5b"               # WandB 项目名
TARGET_NAME = "sacc0.5_bs256_n8x4_l2048_sft_1e-3_mini_bsz64_gall"        # 你要合并的 run name

# 登录 API
api = wandb.Api()

# 获取所有符合 name 的 runs
runs = api.runs(f"{ENTITY}/{PROJECT}", filters={"display_name": TARGET_NAME})

print(f"Found {len(runs)} runs with name '{TARGET_NAME}'")

# 收集所有 run 的历史数据
all_history = []
merged_config = {}

for run in runs:
    print(f"Fetching run: {run.id}")
    history = run.history(samples=100000)
    if not history.empty:
        history["__run_id"] = run.id  # 可选：保留原 run 来源
        history = history.head(400)
        all_history.append(history)

    # 合并 config（B 中配置会覆盖 A）
    merged_config.update(run.config)

# 合并所有历史记录
df_merged = pd.concat(all_history, ignore_index=True)

# 按 step 排序并去重（保留最后一个重复的 step）
df_merged = df_merged.sort_values("_step").drop_duplicates("_step", keep="last").reset_index(drop=True)

print(f"Total merged steps: {len(df_merged)}")

# 上传为一个新的 run
new_run = wandb.init(project=PROJECT, config=merged_config, name=f"{TARGET_NAME}")

for _, row in df_merged.iterrows():
    step = int(row["_step"])
    log_data = row.dropna().drop(labels=["_step", "__run_id"], errors="ignore").to_dict()
    wandb.log(log_data, step=step)

new_run.finish()
print("✅ Merged run uploaded.")
