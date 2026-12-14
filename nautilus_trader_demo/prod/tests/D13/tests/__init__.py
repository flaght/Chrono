"""D13 单测。

生产代码直接依赖 ``nautilus_trader``；测试使用 NT 自带的 ``TestClock`` 与原生
``Cache``／``MessageBus``／``Portfolio``（见 ``_harness``），验证四角色规则、
文件校验、换月链和原生调用参数。连续复权与 Actor 生命周期的完整运行仍需执行
``demo`` 核验。

运行（使用已安装 nautilus_trader 的解释器）：

    cd prod/tests/D13
    /workspace/worker/env/nautilus-uv/bin/python -m unittest discover -s tests -t .
"""