"""16：检查 1.231.0 是否暴露可调用的原生拒单入口（不启动回测）。"""

from nautilus_trader.trading.strategy import Strategy


def main() -> None:
    print(f"Strategy._deny_order 可见={hasattr(Strategy, '_deny_order')}")
    print(f"Strategy.deny_order 可见={hasattr(Strategy, 'deny_order')}")
    print(f"Strategy 含 deny 的属性={[n for n in dir(Strategy) if 'deny' in n.lower()]}")
    try:
        from nautilus_trader.trading import ExecutionAlgorithm
    except ImportError as e:
        print(f"ExecutionAlgorithm 导入失败：{e}")
    else:
        print(f"ExecutionAlgorithm.deny_order 可见={hasattr(ExecutionAlgorithm, 'deny_order')}")


if __name__ == "__main__":
    main()