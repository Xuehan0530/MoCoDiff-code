import pandas as pd
import matplotlib.pyplot as plt

# =========================
# 1. 读取真实数据 (512 Pairs)
# =========================
filepath = "fig7_full512_data.xlsx"
df = pd.read_excel(filepath, sheet_name="Curves")

# 过滤掉末尾的 MEAN 汇总行，仅保留 1~32 的 segment 数据
df = df[pd.to_numeric(df["segment"], errors="coerce").notnull()].copy()
df["segment"] = df["segment"].astype(int)

# X轴: 生成的动作索引 (1 到 32)
motion_idx = df["segment"].values

# 提取 SRA 与 AUJ 原始数据
sra_ours = df["ours_SRA_pct"].values
sra_smoothi = df["smoodi_SRA_pct"].values

auj_ours = df["ours_AUJ"].values
auj_smoothi = df["smoodi_AUJ"].values

# =========================
# 2. 绘图代码 
# =========================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# --- Plot 1: SRA ---
ax1 = axes[0]
ax1.plot(motion_idx, sra_smoothi, color='#ff7f0e', marker='s', markersize=8, markeredgewidth=1.8, alpha=0.95, linewidth=4.5, label="AutoMLD+SMooDi")
ax1.plot(motion_idx, sra_ours, color='#1f77b4', marker='o', markersize=8, markeredgewidth=1.8, alpha=0.95, linewidth=4.5, label="Ours")

ax1.set_xlabel("Number of Generated Motions", fontsize=16, fontweight='bold')
ax1.set_ylabel("SRA (Higher is Better)", fontsize=16, fontweight='bold')
ax1.set_title("Long-horizon Style Recognition Accuracy (SRA)", fontsize=18, fontweight='bold')
ax1.legend(fontsize=13, prop={'weight': 'bold'})
ax1.tick_params(axis='both', which='major', labelsize=13)
for label in ax1.get_xticklabels() + ax1.get_yticklabels():
    label.set_fontweight('bold')
ax1.grid(True, linestyle=':', alpha=0.6)

# --- Plot 2: AUJ ---
ax2 = axes[1]
ax2.plot(motion_idx, auj_smoothi, color='#ff7f0e', marker='s', markersize=8, markeredgewidth=1.8, alpha=0.95, linewidth=4.5, label="AutoMLD+SMooDi")
ax2.plot(motion_idx, auj_ours, color='#1f77b4', marker='o', markersize=8, markeredgewidth=1.8, alpha=0.95, linewidth=4.5, label="Ours")

ax2.set_xlabel("Number of Generated Motions", fontsize=16, fontweight='bold')
ax2.set_ylabel("AUJ (Lower is Better)", fontsize=16, fontweight='bold')
ax2.set_title("Long-horizon Physical Stability (AUJ)", fontsize=18, fontweight='bold')
ax2.legend(fontsize=13, prop={'weight': 'bold'})
ax2.tick_params(axis='both', which='major', labelsize=13)
for label in ax2.get_xticklabels() + ax2.get_yticklabels():
    label.set_fontweight('bold')
ax2.grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
# 如需保存高清图片或矢量图，取消下面两行注释：
# plt.savefig("fig7_full512.png", dpi=300, bbox_inches="tight")
# plt.savefig("fig7_full512.pdf", bbox_inches="tight")
plt.show()