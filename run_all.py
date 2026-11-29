"""一键复现：测试 → 质检 → 回放打分 → 敏感性 → 交叉核对 → 区间检查 → 画图。结果写到 out/。

  python run_all.py           # 完整复现，区间检查 300 次模拟，较慢
  python run_all.py --quick   # 区间检查只做 30 次，几分钟跑完
"""
import subprocess
import sys
import time

STEPS = [
    ("测试", ["-m", "pytest", "-q"]),
    ("数据质检", ["qc.py"]),
    ("开发期回放 2013-2022", ["validate.py", "--period", "dev"]),
    ("检验期回放 2023 起（锁定规格）", ["validate.py", "--period", "test",
                                      "--spec", "specs/spec_v1.json", "--confirm-locked"]),
    ("合并成绩", ["validate.py", "--period", "pooled"]),
    ("敏感性分析", ["sensitivity.py"]),
    ("Coinbase 交叉核对", ["crosscheck.py"]),
    ("两家差别拆解", ["source_gap.py"]),
    ("95% 区间检查", ["ci_check.py", "--sims", "30" if "--quick" in sys.argv else "300"]),
    ("画图", ["make_figures.py"]),
]

for i, (name, args) in enumerate(STEPS, 1):
    print(f"\n[{i}/{len(STEPS)}] {name}", flush=True)
    t = time.time()
    subprocess.run([sys.executable, *args], check=True, stdout=subprocess.DEVNULL if name != "测试" else None)
    print(f"      完成，{time.time() - t:.0f} 秒", flush=True)

print("\n全部完成。主要结果：out/dev/report.md、out/test/report.md、out/pooled.md、"
      "out/sensitivity/report.md、out/crosscheck/、out/ci_check/report.md、out/figures/")
