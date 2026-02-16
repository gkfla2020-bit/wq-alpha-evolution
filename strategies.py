"""
IQC 상위권 전략 시드 v2
- 기존 18개 + 신규 복합 멀티팩터 전략
- 멀티라인 Regular Expression 전략
- 조건부 로직 전략
- 리전별 특화 전략
- delay=0 전용 전략
- Self-Correlation 회피를 위한 구조적 다양성

BRAIN API에서 확인된 실제 연산자/필드만 사용
"""

import random
from alpha_ast import (
    Node, rand_window, rand_tree, rand_multiline,
    SHORT_WINDOWS, LONG_WINDOWS, WINDOWS,
    SENTIMENT_FIELDS, SHORT_INTEREST_FIELDS, OPTION_FIELDS,
)


class StrategySeeds:

    # ═══════════════════════════════════════════════════════
    # 기존 18개 전략 (FastExpression)
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def short_term_reversal() -> Node:
        w = random.choice([3, 5, 10])
        f = random.choice(["close", "returns", "vwap"])
        delta = Node("ts_op", "ts_delta", [Node("field", f)], w)
        return Node("unary", "reverse", [Node("unary", "rank", [delta])])

    @staticmethod
    def momentum_reversal() -> Node:
        sw = random.choice(SHORT_WINDOWS)
        lw = random.choice(LONG_WINDOWS)
        f = random.choice(["close", "returns"])
        short = Node("ts_op", "ts_rank", [Node("field", f)], sw)
        long = Node("ts_op", "ts_rank", [Node("field", f)], lw)
        return Node("unary", "rank", [
            Node("binary", "-", [Node("unary", "reverse", [short]), long])
        ])

    @staticmethod
    def volume_price_divergence() -> Node:
        w = random.choice([10, 20, 40, 60])
        return Node("unary", "reverse", [Node("unary", "rank", [
            Node("ts_op2", "ts_corr", [
                Node("field", "close"), Node("field", "volume")], w)
        ])])

    @staticmethod
    def fundamental_value() -> Node:
        pairs = [
            ("ebitda", "enterprise_value"), ("ebit", "enterprise_value"),
            ("cashflow_op", "cap"), ("eps", "cap"),
            ("cashflow", "assets"), ("equity", "assets"),
        ]
        num, denom = random.choice(pairs)
        return Node("unary", "rank", [
            Node("binary", "/", [
                Node("field", num),
                Node("binary", "+", [Node("field", denom),
                                     Node("number", "0.000001")])])
        ])

    @staticmethod
    def mean_reversion_zscore() -> Node:
        w = random.choice([5, 10, 20])
        f = random.choice(["close", "vwap"])
        return Node("unary", "reverse", [Node("unary", "rank", [
            Node("ts_op", "ts_zscore", [Node("field", f)], w)
        ])])

    @staticmethod
    def liquidity_shock() -> Node:
        w = random.choice([10, 20, 60])
        vol_ratio = Node("binary", "/", [
            Node("field", "volume"),
            Node("binary", "+", [
                Node("ts_op", "ts_mean", [Node("field", "volume")], w),
                Node("number", "0.000001")])])
        price = Node("ts_op", "ts_delta", [Node("field", "close")],
                      random.choice([1, 3, 5]))
        return Node("unary", "reverse", [Node("unary", "zscore", [
            Node("binary", "*", [
                Node("unary", "rank", [vol_ratio]),
                Node("unary", "rank", [price])])])])

    @staticmethod
    def multi_horizon() -> Node:
        s = Node("ts_op", "ts_rank", [Node("field", "returns")],
                  random.choice([5, 10]))
        m = Node("ts_op", "ts_rank", [Node("field", "returns")],
                  random.choice([20, 40]))
        l = Node("ts_op", "ts_rank", [Node("field", "returns")],
                  random.choice([60, 120]))
        return Node("unary", "reverse", [Node("unary", "rank", [
            Node("binary", "+", [Node("binary", "+", [s, m]), l])
        ])])

    @staticmethod
    def volatility_regime() -> Node:
        sv = Node("ts_op", "ts_std_dev", [Node("field", "returns")],
                   random.choice([5, 10]))
        lv = Node("ts_op", "ts_std_dev", [Node("field", "returns")],
                   random.choice([60, 120]))
        return Node("unary", "reverse", [Node("unary", "rank", [
            Node("binary", "/", [sv, Node("binary", "+", [
                lv, Node("number", "0.000001")])])])])

    @staticmethod
    def price_range_breakout() -> Node:
        w = random.choice([10, 20, 40])
        return Node("unary", "reverse", [Node("unary", "rank", [
            Node("binary", "/", [
                Node("binary", "-", [Node("field", "close"),
                    Node("ts_op", "ts_min", [Node("field", "low")], w)]),
                Node("binary", "+", [
                    Node("binary", "-", [
                        Node("ts_op", "ts_max", [Node("field", "high")], w),
                        Node("ts_op", "ts_min", [Node("field", "low")], w)]),
                    Node("number", "0.000001")])])])])

    @staticmethod
    def vwap_deviation() -> Node:
        return Node("unary", "reverse", [Node("unary", "rank", [
            Node("binary", "/", [
                Node("binary", "-", [Node("field", "close"),
                                     Node("field", "vwap")]),
                Node("binary", "+", [Node("field", "vwap"),
                                     Node("number", "0.000001")])])])])

    @staticmethod
    def adv_ratio() -> Node:
        return Node("unary", "reverse", [Node("unary", "rank", [
            Node("binary", "/", [
                Node("field", "volume"),
                Node("binary", "+", [Node("field", "adv20"),
                                     Node("number", "0.000001")])])])])

    @staticmethod
    def decay_momentum() -> Node:
        w = random.choice([5, 10, 20])
        return Node("unary", "reverse", [Node("unary", "rank", [
            Node("ts_op", "ts_decay_linear", [Node("field", "returns")], w)
        ])])

    @staticmethod
    def close_high_low() -> Node:
        return Node("unary", "reverse", [Node("unary", "rank", [
            Node("binary", "/", [
                Node("binary", "-", [Node("field", "close"),
                                     Node("field", "low")]),
                Node("binary", "+", [
                    Node("binary", "-", [Node("field", "high"),
                                         Node("field", "low")]),
                    Node("number", "0.000001")])])])])

    @staticmethod
    def ts_av_diff_reversal() -> Node:
        w = random.choice([5, 10, 20])
        f = random.choice(["close", "vwap", "volume"])
        return Node("unary", "reverse", [Node("unary", "rank", [
            Node("ts_op", "ts_av_diff", [Node("field", f)], w)
        ])])

    @staticmethod
    def debt_ratio_change() -> Node:
        w = random.choice([60, 120, 252])
        ratio = Node("binary", "/", [
            Node("field", "debt"),
            Node("binary", "+", [Node("field", "assets"),
                                 Node("number", "0.000001")])])
        return Node("unary", "reverse", [Node("unary", "rank", [
            Node("ts_op", "ts_delta", [ratio], w)
        ])])

    @staticmethod
    def ebitda_ev_rank() -> Node:
        f = random.choice(["fnd17_ebitda2ev", "fnd17_ebitda2ev_ttm"])
        return Node("unary", "rank", [Node("field", f)])

    @staticmethod
    def analyst_estimate_momentum() -> Node:
        f = random.choice(["anl4_ebit_value", "anl4_ebitda_value",
                           "est_eps", "est_sales"])
        w = random.choice([20, 40, 60])
        return Node("unary", "rank", [
            Node("ts_op", "ts_delta", [Node("field", f)], w)])

    @staticmethod
    def beta_reversal() -> Node:
        f = random.choice(["beta_last_60_days_spy",
                           "beta_last_30_days_spy",
                           "beta_last_90_days_spy"])
        return Node("unary", "reverse", [Node("unary", "rank", [
            Node("field", f)])])

    # ═══════════════════════════════════════════════════════
    # 신규: 복합 멀티팩터 전략 (FastExpression)
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def multifactor_momentum_value() -> Node:
        """모멘텀 + 밸류 복합"""
        mom = Node("ts_op", "ts_rank", [Node("field", "returns")],
                    random.choice([20, 40, 60]))
        val = Node("unary", "rank", [Node("binary", "/", [
            Node("field", "ebitda"),
            Node("binary", "+", [Node("field", "enterprise_value"),
                                 Node("number", "0.000001")])])])
        w_m = round(random.uniform(0.3, 0.7), 2)
        w_v = round(1.0 - w_m, 2)
        combo = Node("binary", "+", [
            Node("binary", "*", [Node("number", str(w_m)), mom]),
            Node("binary", "*", [Node("number", str(w_v)), val])])
        return Node("unary", "reverse", [Node("unary", "rank", [combo])])

    @staticmethod
    def multifactor_quality_value() -> Node:
        """퀄리티 + 밸류 복합"""
        quality = Node("unary", "rank", [Node("binary", "/", [
            Node("field", "cashflow_op"),
            Node("binary", "+", [Node("field", "assets"),
                                 Node("number", "0.000001")])])])
        value = Node("unary", "rank", [Node("field",
            random.choice(["fnd17_ebitda2ev", "fnd17_ebitda2ev_ttm"]))])
        return Node("unary", "rank", [
            Node("binary", "+", [quality, value])])

    @staticmethod
    def conditional_momentum() -> Node:
        """조건부 모멘텀: 변동성 낮으면 모멘텀, 높으면 반전"""
        vol = Node("ts_op", "ts_std_dev", [Node("field", "returns")],
                    random.choice([10, 20]))
        vol_threshold = Node("ts_op", "ts_mean", [
            Node("ts_op", "ts_std_dev", [Node("field", "returns")], 20)], 60)
        mom = Node("ts_op", "ts_rank", [Node("field", "returns")],
                    random.choice([20, 40]))
        rev = Node("unary", "reverse", [
            Node("ts_op", "ts_rank", [Node("field", "returns")],
                  random.choice([5, 10]))])
        cond = Node("binary", "<", [vol, vol_threshold])
        return Node("unary", "rank", [
            Node("ternary", "?:", [cond, mom, rev])])

    @staticmethod
    def volume_momentum_interaction() -> Node:
        """거래량-모멘텀 상호작용"""
        vol_surge = Node("binary", "/", [
            Node("field", "volume"),
            Node("binary", "+", [
                Node("ts_op", "ts_mean", [Node("field", "volume")],
                      random.choice([10, 20])),
                Node("number", "0.000001")])])
        mom = Node("ts_op", "ts_delta", [Node("field", "close")],
                    random.choice([5, 10, 20]))
        return Node("unary", "reverse", [Node("unary", "rank", [
            Node("binary", "*", [
                Node("unary", "rank", [vol_surge]),
                Node("unary", "rank", [mom])])])])

    @staticmethod
    def earnings_surprise_momentum() -> Node:
        """어닝 서프라이즈 모멘텀"""
        est = random.choice(["est_eps", "est_sales", "est_ebitda"])
        actual = random.choice(["eps", "ebitda", "ebit"])
        surprise = Node("binary", "-", [
            Node("field", actual),
            Node("ts_op", "ts_delay", [Node("field", est)],
                  random.choice([60, 120]))])
        return Node("unary", "rank", [Node("unary", "zscore", [surprise])])

    @staticmethod
    def mean_reversion_with_volume() -> Node:
        """거래량 확인 평균 회귀"""
        price_dev = Node("ts_op", "ts_zscore", [Node("field", "close")],
                          random.choice([10, 20]))
        vol_confirm = Node("binary", ">", [
            Node("field", "volume"),
            Node("ts_op", "ts_mean", [Node("field", "volume")],
                  random.choice([10, 20]))])
        return Node("unary", "reverse", [Node("unary", "rank", [
            Node("ternary", "?:", [
                vol_confirm,
                Node("binary", "*", [
                    Node("number", "1.5"), price_dev]),
                price_dev])])])

    @staticmethod
    def cashflow_yield_momentum() -> Node:
        """캐시플로우 수익률 모멘텀"""
        cf_yield = Node("binary", "/", [
            Node("field", "cashflow_op"),
            Node("binary", "+", [Node("field", "cap"),
                                 Node("number", "0.000001")])])
        cf_mom = Node("ts_op", "ts_delta", [cf_yield],
                       random.choice([60, 120, 252]))
        return Node("unary", "rank", [cf_mom])

    # ═══════════════════════════════════════════════════════
    # 신규: 확장 데이터셋 전략
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def sentiment_reversal() -> Node:
        """뉴스 센티먼트 반전"""
        if not SENTIMENT_FIELDS:
            return StrategySeeds.short_term_reversal()
        sent = random.choice(SENTIMENT_FIELDS)
        return Node("unary", "reverse", [Node("unary", "rank", [
            Node("ts_op", "ts_zscore", [Node("field", sent)],
                  random.choice([5, 10, 20]))])])

    @staticmethod
    def short_interest_signal() -> Node:
        """공매도 비율 시그널"""
        if not SHORT_INTEREST_FIELDS:
            return StrategySeeds.fundamental_value()
        si = random.choice(SHORT_INTEREST_FIELDS)
        return Node("unary", "reverse", [Node("unary", "rank", [
            Node("ts_op", "ts_delta", [Node("field", si)],
                  random.choice([10, 20, 40]))])])

    @staticmethod
    def implied_vol_signal() -> Node:
        """옵션 내재변동성 시그널"""
        if not OPTION_FIELDS:
            return StrategySeeds.volatility_regime()
        iv = random.choice(OPTION_FIELDS)
        return Node("unary", "reverse", [Node("unary", "rank", [
            Node("field", iv)])])

    # ═══════════════════════════════════════════════════════
    # 신규: 멀티라인 Regular Expression 전략
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def multiline_multifactor() -> Node:
        """멀티라인 멀티팩터 (3~5개 시그널 조합)"""
        return rand_multiline(max_depth=4, num_vars=random.randint(3, 5))

    @staticmethod
    def multiline_conditional() -> Node:
        """멀티라인 조건부 전략"""
        # 시장 상태 판단 → 팩터 선택
        vol_signal = Node("ts_op", "ts_std_dev",
                          [Node("field", "returns")], 20)
        mom_signal = Node("unary", "rank", [
            Node("ts_op", "ts_rank", [Node("field", "returns")], 40)])
        val_signal = Node("unary", "rank", [Node("field",
            random.choice(["fnd17_ebitda2ev", "fnd17_ebitda2ev_ttm"]))])
        rev_signal = Node("unary", "reverse", [Node("unary", "rank", [
            Node("ts_op", "ts_zscore", [Node("field", "close")], 10)])])

        children = [
            Node("assign", "", [vol_signal], var_name="vol"),
            Node("assign", "", [mom_signal], var_name="mom"),
            Node("assign", "", [val_signal], var_name="val"),
            Node("assign", "", [rev_signal], var_name="rev"),
        ]

        # 조건부 최종 조합
        cond = Node("binary", "<", [Node("field", "vol"),
                                     Node("number", "0.02")])
        final = Node("ternary", "?:", [
            cond,
            Node("binary", "+", [Node("field", "mom"), Node("field", "val")]),
            Node("binary", "+", [Node("field", "rev"), Node("field", "val")]),
        ])
        children.append(final)
        return Node("block", "", children)

    # ═══════════════════════════════════════════════════════
    # 신규: delay=0 전용 전략
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def intraday_reversal() -> Node:
        """일중 반전 (delay=0 전용)"""
        gap = Node("binary", "/", [
            Node("binary", "-", [Node("field", "open"),
                                 Node("ts_op", "ts_delay",
                                      [Node("field", "close")], 1)]),
            Node("binary", "+", [
                Node("ts_op", "ts_delay", [Node("field", "close")], 1),
                Node("number", "0.000001")])])
        return Node("unary", "reverse", [Node("unary", "rank", [gap])])

    @staticmethod
    def close_auction_effect() -> Node:
        """장 마감 효과 (delay=0 전용)"""
        close_vs_high = Node("binary", "/", [
            Node("binary", "-", [Node("field", "high"),
                                 Node("field", "close")]),
            Node("binary", "+", [
                Node("binary", "-", [Node("field", "high"),
                                     Node("field", "low")]),
                Node("number", "0.000001")])])
        return Node("unary", "reverse", [Node("unary", "rank", [
            Node("ts_op", "ts_mean", [close_vs_high],
                  random.choice([3, 5, 10]))])])

    # ═══════════════════════════════════════════════════════
    # 신규: 리전별 특화 전략
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def asia_value_momentum() -> Node:
        """아시아 시장 밸류+모멘텀 (CHN/KOR/JPN)"""
        val = Node("unary", "rank", [Node("binary", "/", [
            Node("field", "ebitda"),
            Node("binary", "+", [Node("field", "enterprise_value"),
                                 Node("number", "0.000001")])])])
        mom = Node("ts_op", "ts_rank", [Node("field", "returns")],
                    random.choice([40, 60, 120]))
        # 아시아에서는 밸류 비중 높게
        return Node("unary", "rank", [
            Node("binary", "+", [
                Node("binary", "*", [Node("number", "0.6"), val]),
                Node("binary", "*", [Node("number", "0.4"),
                                     Node("unary", "reverse", [mom])])])])

    @staticmethod
    def small_cap_quality() -> Node:
        """소형주 퀄리티 (경쟁 적은 유니버스용)"""
        roa = Node("binary", "/", [
            Node("field", random.choice(["cashflow_op", "ebit"])),
            Node("binary", "+", [Node("field", "assets"),
                                 Node("number", "0.000001")])])
        low_debt = Node("unary", "reverse", [Node("unary", "rank", [
            Node("binary", "/", [
                Node("field", "debt"),
                Node("binary", "+", [Node("field", "equity"),
                                     Node("number", "0.000001")])])])])
        return Node("unary", "rank", [
            Node("binary", "+", [
                Node("unary", "rank", [roa]), low_debt])])

    # ═══════════════════════════════════════════════════════
    # Self-Correlation 회피 전략
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def decorrelated_composite() -> Node:
        """비상관 복합: 잘 안 쓰이는 필드 조합"""
        rare_fields = (["depre_amort", "cashflow_invst", "cashflow_fin",
                        "cash_st", "debt_st", "employee", "current_ratio"]
                       + SENTIMENT_FIELDS + SHORT_INTEREST_FIELDS)
        f1 = random.choice(rare_fields)
        f2 = random.choice(rare_fields)
        while f2 == f1:
            f2 = random.choice(rare_fields)
        w = random.choice(WINDOWS)
        return Node("unary", "rank", [
            Node("ts_op2", "ts_corr", [
                Node("ts_op", "ts_delta", [Node("field", f1)], w),
                Node("ts_op", "ts_delta", [Node("field", f2)], w)], w)])

    @staticmethod
    def triple_interaction() -> Node:
        """3중 상호작용: 가격 × 거래량 × 펀더멘탈"""
        price_sig = Node("ts_op", "ts_zscore", [Node("field", "close")],
                          random.choice([10, 20]))
        vol_sig = Node("unary", "rank", [Node("binary", "/", [
            Node("field", "volume"),
            Node("binary", "+", [Node("field", "adv20"),
                                 Node("number", "0.000001")])])])
        fund_sig = Node("unary", "rank", [Node("ts_op", "ts_delta", [
            Node("field", random.choice(["eps", "ebitda", "cashflow_op"]))],
            random.choice([60, 120]))])
        return Node("unary", "reverse", [Node("unary", "rank", [
            Node("binary", "*", [
                Node("binary", "*", [price_sig, vol_sig]),
                fund_sig])])])

    @staticmethod
    def cross_field_residual() -> Node:
        """잔차 기반: 두 필드의 관계에서 벗어난 종목 포착"""
        f1 = random.choice(["cashflow_op", "ebitda", "ebit", "eps"])
        f2 = random.choice(["cap", "enterprise_value", "assets"])
        w = random.choice([20, 60, 120])
        # ts_regression residual 근사: actual - predicted
        ratio = Node("binary", "/", [
            Node("field", f1),
            Node("binary", "+", [Node("field", f2), Node("number", "0.000001")])])
        mean_ratio = Node("ts_op", "ts_mean", [ratio], w)
        residual = Node("binary", "-", [ratio, mean_ratio])
        return Node("unary", "rank", [residual])

    @staticmethod
    def institution_flow_signal() -> Node:
        """기관 자금 흐름 시그널: 잘 안 쓰이는 institution 필드 활용"""
        inst_fields = [
            "aggregate_equity_value_institutions",
            "count_institutional_buyers_security",
            "count_institutional_sellers_security",
            "aggregate_share_count_institutions",
        ]
        f = random.choice(inst_fields)
        w = random.choice([10, 20, 40])
        return Node("unary", "rank", [
            Node("ts_op", "ts_delta", [
                Node("unary", "rank", [Node("field", f)])], w)])

    @staticmethod
    def option_implied_momentum() -> Node:
        """옵션 내재 모멘텀: call_breakeven 변화율"""
        short_be = random.choice(["call_breakeven_10", "call_breakeven_20", "call_breakeven_30"])
        long_be = random.choice(["call_breakeven_90", "call_breakeven_120", "call_breakeven_180"])
        w = random.choice([5, 10, 20])
        short_chg = Node("ts_op", "ts_delta", [Node("field", short_be)], w)
        long_chg = Node("ts_op", "ts_delta", [Node("field", long_be)], w)
        spread = Node("binary", "-", [
            Node("unary", "rank", [short_chg]),
            Node("unary", "rank", [long_chg])])
        return Node("unary", "rank", [spread])

    @staticmethod
    def analyst_revision_divergence() -> Node:
        """애널리스트 추정치 발산: 여러 추정치 간 불일치"""
        est_pairs = [
            ("est_eps", "est_sales"), ("est_ebitda", "est_ebit"),
            ("est_netprofit", "est_eps"), ("est_capex", "est_sales"),
        ]
        f1, f2 = random.choice(est_pairs)
        w = random.choice([20, 40, 60])
        rank1 = Node("ts_op", "ts_rank", [Node("field", f1)], w)
        rank2 = Node("ts_op", "ts_rank", [Node("field", f2)], w)
        divergence = Node("unary", "abs", [
            Node("binary", "-", [rank1, rank2])])
        return Node("unary", "reverse", [Node("unary", "rank", [divergence])])

    @staticmethod
    def risk_adjusted_value() -> Node:
        """리스크 조정 밸류: 펀더멘탈 / 변동성"""
        val_field = random.choice(["ebitda", "cashflow_op", "eps", "ebit"])
        w = random.choice([20, 40, 60])
        value = Node("binary", "/", [
            Node("field", val_field),
            Node("binary", "+", [Node("field", "cap"), Node("number", "0.000001")])])
        vol = Node("ts_op", "ts_std_dev", [Node("field", "returns")], w)
        risk_adj = Node("binary", "/", [
            Node("unary", "rank", [value]),
            Node("binary", "+", [Node("unary", "rank", [vol]),
                                 Node("number", "0.01")])])
        return Node("unary", "rank", [risk_adj])

    @staticmethod
    def composite_rank_spread() -> Node:
        """복합 랭크 스프레드: 여러 시그널의 랭크 합산"""
        signals = random.sample([
            "cashflow_op", "ebitda", "eps", "equity",
            "current_ratio", "depre_amort", "debt_st",
        ], 3)
        w = random.choice([20, 40, 60])
        ranks = [Node("unary", "rank", [
            Node("ts_op", "ts_delta", [Node("field", f)], w)])
            for f in signals]
        combo = Node("binary", "+", [
            Node("binary", "+", [ranks[0], ranks[1]]),
            ranks[2]])
        return Node("unary", "rank", [combo])

    # ═══════════════════════════════════════════════════════
    # 전략 목록
    # ═══════════════════════════════════════════════════════

    @classmethod
    def all_strategies(cls) -> list:
        """기존 18개 + 신규 전략"""
        return [
            # 기존 18개
            cls.short_term_reversal,
            cls.momentum_reversal,
            cls.volume_price_divergence,
            cls.fundamental_value,
            cls.mean_reversion_zscore,
            cls.liquidity_shock,
            cls.multi_horizon,
            cls.volatility_regime,
            cls.price_range_breakout,
            cls.vwap_deviation,
            cls.adv_ratio,
            cls.decay_momentum,
            cls.close_high_low,
            cls.ts_av_diff_reversal,
            cls.debt_ratio_change,
            cls.ebitda_ev_rank,
            cls.analyst_estimate_momentum,
            cls.beta_reversal,
            # 복합 멀티팩터
            cls.multifactor_momentum_value,
            cls.multifactor_quality_value,
            cls.conditional_momentum,
            cls.volume_momentum_interaction,
            cls.earnings_surprise_momentum,
            cls.mean_reversion_with_volume,
            cls.cashflow_yield_momentum,
            # 확장 데이터셋
            cls.sentiment_reversal,
            cls.short_interest_signal,
            cls.implied_vol_signal,
            # 멀티라인
            cls.multiline_multifactor,
            cls.multiline_conditional,
            # delay=0
            cls.intraday_reversal,
            cls.close_auction_effect,
            # 리전별
            cls.asia_value_momentum,
            cls.small_cap_quality,
            # Self-Correlation 회피
            cls.decorrelated_composite,
            cls.triple_interaction,
            # 독창적 패턴 (BRAIN에서 덜 흔한 조합)
            cls.cross_field_residual,
            cls.institution_flow_signal,
            cls.option_implied_momentum,
            cls.analyst_revision_divergence,
            cls.risk_adjusted_value,
            cls.composite_rank_spread,
        ]

    @classmethod
    def delay0_strategies(cls) -> list:
        """delay=0 전용 전략"""
        return [
            cls.intraday_reversal,
            cls.close_auction_effect,
            cls.short_term_reversal,
            cls.vwap_deviation,
            cls.volume_momentum_interaction,
        ]

    @classmethod
    def asia_strategies(cls) -> list:
        """아시아 리전 특화 전략"""
        return [
            cls.asia_value_momentum,
            cls.fundamental_value,
            cls.small_cap_quality,
            cls.ebitda_ev_rank,
            cls.debt_ratio_change,
            cls.multifactor_quality_value,
        ]
