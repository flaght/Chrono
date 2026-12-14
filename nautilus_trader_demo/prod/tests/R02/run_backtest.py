"""R02 薄入口：装配与主流程统一在 kchs.runner。

用法不变：python run_backtest.py --config configs/<名称>.json
"""

from kchs.runner import main

if __name__ == "__main__":
    main()