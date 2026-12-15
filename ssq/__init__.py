"""双色球生成器分层包。

依赖方向（单向，禁止回指）：
    config, data -> features, metrics -> constraints -> sampler -> generator
    features/metrics -> scoring -> generator(可选)
    generator -> backtest
    config/constraints/features -> report
"""
__all__ = ["config", "data", "features", "metrics", "constraints",
           "sampler", "scoring", "generator", "backtest", "report",
           "probability", "ev"]
