"""
패턴 학습기 (Pattern Learner)

Hall of Fame에 축적된 성공 알파들의 공통 구조를 추출하여
초기 population 생성 시 seed 품질을 향상시킨다.

핵심 아이디어:
- 성공 수식에서 빈출 연산자/필드/구조 패턴을 통계적으로 추출
- 추출된 패턴을 기반으로 "학습된 랜덤 트리"를 생성
- 완전 랜덤 대비 유망 영역에서 탐색을 시작하므로 수렴 속도 향상
"""

import random
import re
from collections import Counter, defaultdict
from alpha_ast import Node, rand_tree, rand_window


class PatternLearner:
    """성공 알파 패턴 분석 및 학습 기반 시드 생성"""

    def __init__(self):
        self.field_freq: Counter = Counter()
        self.op_freq: Counter = Counter()
        self.ts_op_freq: Counter = Counter()
        self.window_freq: Counter = Counter()
        self.bigram_freq: Counter = Counter()  # (parent_op, child_op) 쌍
        self.depth_dist: Counter = Counter()
        self.total_analyzed = 0

    def analyze(self, expressions: list[dict]):
        """
        hall_of_fame 엔트리 리스트에서 패턴 추출.
        각 엔트리: {"expression": str, "iqc_score": float, ...}
        """
        for entry in expressions:
            expr = entry.get("expression", "")
            score = float(entry.get("iqc_score", 0))
            if not expr or score <= 0:
                continue

            # 점수 기반 가중치 (높은 점수 = 더 많이 반영)
            weight = max(1, int(score))

            self._extract_fields(expr, weight)
            self._extract_operators(expr, weight)
            self._extract_windows(expr, weight)
            self.total_analyzed += 1

    def _extract_fields(self, expr: str, weight: int):
        """수식에서 데이터 필드 추출"""
        # BRAIN 필드 패턴: 영문 소문자+숫자+언더스코어, 연산자가 아닌 것
        known_ops = {
            "rank", "group_rank", "group_neutralize", "ts_rank", "ts_delay",
            "ts_delta", "ts_av_diff", "ts_std_dev", "ts_zscore", "ts_mean",
            "ts_sum", "ts_min", "ts_max", "ts_argmin", "ts_argmax",
            "ts_skewness", "ts_kurtosis", "ts_corr", "ts_covariance",
            "ts_regression", "ts_decay_linear", "ts_decay_exp_window",
            "ts_product", "ts_count_nans", "ts_moment", "ts_entropy",
            "ts_median", "ts_percentage", "ts_scale", "abs", "log", "sign",
            "power", "max", "min", "if", "less", "greater", "equal",
            "and", "or", "not", "sigmoid", "tanh", "clamp", "bucket",
            "pasteurize", "filter", "inst_tvr", "densify", "tail",
            "trade_when", "decay_linear", "decay_exp_window",
            "group_mean", "group_median", "group_max", "group_min",
            "group_sum", "group_std_dev", "group_count", "group_percentage",
            "group_zscore", "group_normalize",
        }
        tokens = re.findall(r'[a-z][a-z0-9_]*', expr)
        for tok in tokens:
            if tok not in known_ops and len(tok) > 1:
                self.field_freq[tok] += weight

    def _extract_operators(self, expr: str, weight: int):
        """수식에서 연산자 추출"""
        # 함수 호출 패턴
        ops = re.findall(r'([a-z_]+)\s*\(', expr)
        for op in ops:
            self.op_freq[op] += weight
            if op.startswith("ts_"):
                self.ts_op_freq[op] += weight

    def _extract_windows(self, expr: str, weight: int):
        """시계열 연산자의 윈도우 크기 추출"""
        # ts_xxx(field, window) 패턴에서 window 추출
        windows = re.findall(r'ts_\w+\([^,]+,\s*(\d+)\)', expr)
        for w in windows:
            self.window_freq[int(w)] += weight

    def top_fields(self, n: int = 20) -> list[str]:
        """빈출 필드 상위 n개"""
        return [f for f, _ in self.field_freq.most_common(n)]

    def top_operators(self, n: int = 15) -> list[str]:
        """빈출 연산자 상위 n개"""
        return [op for op, _ in self.op_freq.most_common(n)]

    def top_windows(self, n: int = 8) -> list[int]:
        """빈출 윈도우 크기 상위 n개"""
        return [w for w, _ in self.window_freq.most_common(n)]

    def generate_learned_tree(self, max_depth: int = 4) -> Node:
        """
        학습된 패턴 기반으로 트리 생성.
        빈출 필드/연산자를 우선 사용하되, 일정 확률로 랜덤 요소 주입.
        """
        if self.total_analyzed < 5:
            return rand_tree(max_depth=max_depth)

        top_fields = self.top_fields(15)
        top_ops = self.top_operators(10)
        top_windows = self.top_windows(6)

        if not top_fields:
            return rand_tree(max_depth=max_depth)

        return self._build_learned_node(
            max_depth, top_fields, top_ops, top_windows, depth=0,
        )

    def _build_learned_node(
        self, max_depth: int, fields: list, ops: list, windows: list, depth: int,
    ) -> Node:
        """재귀적으로 학습 기반 노드 생성"""
        # 탐험 확률: 30%는 완전 랜덤 (다양성 유지)
        if random.random() < 0.3:
            return rand_tree(max_depth=max(1, max_depth - depth))

        # 리프 노드
        if depth >= max_depth:
            if random.random() < 0.7:
                return Node("field", random.choice(fields))
            else:
                return Node("const", round(random.uniform(0.01, 2.0), 2))

        # 연산자 선택 (학습 기반)
        ts_ops = [op for op in ops if op.startswith("ts_")]
        rank_ops = [op for op in ops if "rank" in op or "neutralize" in op]

        r = random.random()
        if r < 0.35 and ts_ops:
            # 시계열 연산자
            op = random.choice(ts_ops)
            window = random.choice(windows) if windows else rand_window()
            child = self._build_learned_node(
                max_depth, fields, ops, windows, depth + 1,
            )
            return Node("func", op, [child, Node("const", window)])

        elif r < 0.55 and rank_ops:
            # 랭킹/중립화
            op = random.choice(rank_ops)
            child = self._build_learned_node(
                max_depth, fields, ops, windows, depth + 1,
            )
            return Node("func", op, [child])

        elif r < 0.75:
            # 산술 연산
            arith = random.choice(["+", "-", "*", "/"])
            left = self._build_learned_node(
                max_depth, fields, ops, windows, depth + 1,
            )
            right = self._build_learned_node(
                max_depth, fields, ops, windows, depth + 1,
            )
            return Node("op", arith, [left, right])

        else:
            # 단항 연산
            unary = random.choice(["rank", "abs", "log", "sign", "-1 *"])
            if unary == "-1 *":
                child = self._build_learned_node(
                    max_depth, fields, ops, windows, depth + 1,
                )
                return Node("op", "*", [Node("const", -1), child])
            child = self._build_learned_node(
                max_depth, fields, ops, windows, depth + 1,
            )
            return Node("func", unary, [child])

    def get_stats(self) -> dict:
        """학습 통계 반환"""
        return {
            "total_analyzed": self.total_analyzed,
            "unique_fields": len(self.field_freq),
            "unique_operators": len(self.op_freq),
            "top_5_fields": self.top_fields(5),
            "top_5_ops": self.top_operators(5),
            "top_5_windows": self.top_windows(5),
        }
