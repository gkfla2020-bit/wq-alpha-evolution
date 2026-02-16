"""
알파 수식 AST (Abstract Syntax Tree) v2
- FastExpression (한 줄) + Regular Expression (멀티라인) 지원
- 조건부 로직, 변수 할당, 멀티팩터 조합
- 확장 데이터셋 (sentiment, short interest 등)
- Self-Correlation 회피를 위한 구조적 다양성 강화

BRAIN API에서 직접 조회한 실제 지원 연산자 기반
"""

import random
import copy
import hashlib
from dataclasses import dataclass, field


# ============================================================
# 데이터 필드 카테고리 (확장)
# ============================================================

PRICE_FIELDS = ["close", "open", "high", "low", "vwap"]
VOLUME_FIELDS = ["volume", "adv20"]
RETURN_FIELDS = ["returns"]
MARKET_FIELDS = ["cap", "sharesout", "dividend"]

FUNDAMENTAL_FIELDS = [
    "assets", "enterprise_value", "capex", "debt", "equity",
    "ebit", "ebitda", "eps", "debt_lt", "assets_curr",
    "cashflow_op", "cash", "cogs", "bookvalue_ps",
    "debt_st", "cashflow", "cash_st", "cashflow_fin",
    "current_ratio", "cashflow_dividends", "employee",
    "cashflow_invst", "depre_amort",
]

ANALYST_FIELDS = [
    "anl4_adjusted_netincome_ft", "anl4_ebit_value", "anl4_ebitda_value",
    "anl4_capex_value", "anl4_cfo_value", "anl4_tbve_ft",
    "est_capex", "est_eps", "est_sales", "est_netprofit",
    "est_ebitda", "est_ebit",
]

MODEL_FIELDS = [
    "beta_last_60_days_spy", "correlation_last_60_days_spy",
    "beta_last_30_days_spy", "beta_last_90_days_spy",
    "beta_last_360_days_spy", "correlation_last_30_days_spy",
    "correlation_last_90_days_spy", "correlation_last_360_days_spy",
    "analyst_revision_rank_derivative", "cashflow_efficiency_rank_derivative",
    "composite_factor_score_derivative", "earnings_certainty_rank_derivative",
]

RATIO_FIELDS = [
    "fnd17_ebitda2ev", "fnd17_ebitda2ev_ttm", "fnd17_2_ev2ebitda_cur",
    "fnd17_mktcap", "fnd17_3_ev2ebitda_cur",
]

# ── 확장 데이터셋 (BRAIN에서 제공하는 추가 필드) ──
SENTIMENT_FIELDS = [
    "aggregate_sentiment_total", "earnings_release_sentiment_score",
    "earnings_evaluation_sentiment_score", "composite_story_sentiment_score_2",
    "anl47_rawsentiment", "anl47_totalrawsignal",
    "earnings_news_mention_count_fast_d1", "event_occurrence_count_fast_d1",
]

SHORT_INTEREST_FIELDS = [
    "event_sentiment_score_2", "corporate_action_report_sentiment_score",
    "editorial_commentary_sentiment_score_2",
    "analyst_recommendation_change_score_2",
]

OPTION_FIELDS = [
    "call_breakeven_10", "call_breakeven_20", "call_breakeven_30",
    "call_breakeven_60", "call_breakeven_90", "call_breakeven_120",
    "call_breakeven_180", "call_breakeven_270", "call_breakeven_360",
]

INSTITUTION_FIELDS = [
    "aggregate_equity_value_all_owners", "aggregate_equity_value_institutions",
    "count_institutional_sellers_security", "count_institutional_holders_security",
    "aggregate_share_count_all_owners", "aggregate_share_count_institutions",
    "count_institutional_buyers_security",
]

RISK_FIELDS = [
    "daily_specific_return", "current_market_cap_usd",
    "broad_market_factor_score",
]

# ── 리전별 특화 필드 ──
ASIA_FIELDS = [
    "close", "open", "high", "low", "vwap", "volume", "adv20",
    "returns", "cap", "sharesout",
    "assets", "enterprise_value", "ebitda", "ebit", "eps",
    "debt", "equity", "cashflow_op", "book_value_per_share_2",
    "fnd17_ebitda2ev", "fnd17_ebitda2ev_ttm",
]

SAFE_FIELDS = PRICE_FIELDS + VOLUME_FIELDS + RETURN_FIELDS + MARKET_FIELDS
ALL_FIELDS = SAFE_FIELDS + FUNDAMENTAL_FIELDS
ALL_FIELDS_EXT = (SAFE_FIELDS + FUNDAMENTAL_FIELDS + ANALYST_FIELDS
                  + MODEL_FIELDS + RATIO_FIELDS)
ALL_FIELDS_FULL = (ALL_FIELDS_EXT + SENTIMENT_FIELDS
                   + SHORT_INTEREST_FIELDS + OPTION_FIELDS
                   + INSTITUTION_FIELDS + RISK_FIELDS)

FIELD_GROUPS = {
    "price": PRICE_FIELDS,
    "volume": VOLUME_FIELDS,
    "return": RETURN_FIELDS,
    "market": MARKET_FIELDS,
    "fundamental": FUNDAMENTAL_FIELDS,
    "analyst": ANALYST_FIELDS,
    "model": MODEL_FIELDS,
    "ratio": RATIO_FIELDS,
    "sentiment": SENTIMENT_FIELDS,
    "short_interest": SHORT_INTEREST_FIELDS,
    "option": OPTION_FIELDS,
    "institution": INSTITUTION_FIELDS,
    "risk": RISK_FIELDS,
    "asia": ASIA_FIELDS,
}

# 윈도우 크기
WINDOWS = [3, 5, 10, 20, 40, 60, 120, 252]
SHORT_WINDOWS = [3, 5, 10, 20]
LONG_WINDOWS = [60, 120, 252]

# ============================================================
# 연산자 (BRAIN API operators.csv에서 확인된 실제 목록)
# ============================================================

UNARY_OPS = ["rank", "zscore", "scale", "normalize", "log", "abs", "sign", "reverse"]

TS_UNARY_OPS = [
    "ts_rank", "ts_mean", "ts_std_dev", "ts_delta", "ts_delay",
    "ts_min", "ts_max", "ts_sum", "ts_arg_max", "ts_arg_min",
    "ts_av_diff", "ts_product", "ts_decay_linear", "ts_scale",
    "ts_zscore",
]

TS_BINARY_OPS = ["ts_corr", "ts_covariance"]

BINARY_OPS = ["+", "-", "*", "/"]

# 비교 연산자 (조건부 로직용)
COMPARE_OPS = [">", "<", ">=", "<="]


# ============================================================
# AST 노드 (v2: 멀티라인 지원)
# ============================================================

@dataclass
class Node:
    """수식 트리 노드 (FastExpr + Regular 양쪽 지원)"""
    node_type: str  # field, number, unary, binary, ts_op, ts_op2,
                    # ternary, assign, block, group_op
    value: str = ""
    children: list = field(default_factory=list)
    window: int = 0
    var_name: str = ""  # assign 노드용 변수명

    def to_expr(self) -> str:
        """FastExpression (한 줄) 출력"""
        if self.node_type == "field":
            return self.value
        elif self.node_type == "number":
            return self.value
        elif self.node_type == "unary":
            c = self.children[0].to_expr()
            if self.value == "reverse":
                return f"(-1 * {c})"
            return f"{self.value}({c})"
        elif self.node_type == "binary":
            left = self.children[0].to_expr()
            right = self.children[1].to_expr()
            return f"({left} {self.value} {right})"
        elif self.node_type == "ts_op":
            c = self.children[0].to_expr()
            return f"{self.value}({c}, {self.window})"
        elif self.node_type == "ts_op2":
            left = self.children[0].to_expr()
            right = self.children[1].to_expr()
            return f"{self.value}({left}, {right}, {self.window})"
        elif self.node_type == "ternary":
            # condition ? true_val : false_val
            cond = self.children[0].to_expr()
            true_v = self.children[1].to_expr()
            false_v = self.children[2].to_expr()
            return f"(({cond}) ? ({true_v}) : ({false_v}))"
        elif self.node_type == "group_op":
            # group_rank, group_zscore 등
            c = self.children[0].to_expr()
            return f"{self.value}({c}, {self.var_name})"
        elif self.node_type == "block":
            # block이 to_expr()로 올 때: 최종 수식만 리턴 (assign 무시)
            final = [c for c in self.children if c.node_type != "assign"]
            if final:
                return final[-1].to_expr()
            # final 없으면 첫 번째 assign의 값이라도 리턴
            if self.children:
                return self.children[0].to_expr()
            return "close"  # 최후 fallback
        elif self.node_type == "assign":
            # assign이 단독으로 to_expr() 호출되면 값 부분만
            if self.children:
                return self.children[0].to_expr()
            return "close"
        return self.value if self.value else "close"

    def to_regular(self) -> str:
        """Regular Expression (멀티라인) 출력 — 미사용 변수 자동 제거 + validation"""
        if self.node_type == "block":
            assigns = [c for c in self.children if c.node_type == "assign"]
            final = [c for c in self.children if c.node_type != "assign"]
            if not final:
                return self.to_expr()

            final_expr = final[-1].to_expr()

            # 최종 수식에서 실제 참조되는 변수만 남김 (word boundary 체크)
            import re
            used_vars = []
            for a in assigns:
                # 단독 변수명으로 쓰인 경우만 매칭 (필드명 내 부분 문자열 제외)
                pattern = r'(?<![a-zA-Z0-9_])' + re.escape(a.var_name) + r'(?![a-zA-Z0-9_])'
                if re.search(pattern, final_expr):
                    used_vars.append(a)

            # 미사용 변수가 있으면 최종 수식을 재구성
            if len(used_vars) < len(assigns) and used_vars:
                # 사용되는 변수만으로 출력
                assigns = used_vars
            elif not used_vars and assigns:
                # 아무 변수도 안 쓰이면 모든 변수를 가중합으로 재구성
                var_names = [a.var_name for a in assigns]
                final[-1] = _weighted_combination(var_names)
                final_expr = final[-1].to_expr()

            lines = []
            for a in assigns:
                var = a.var_name
                expr = a.children[0].to_expr()
                lines.append(f"{var} = {expr};")
            lines.append(final_expr)
            result = "\n".join(lines)

            # === Validation: 불완전한 멀티라인이면 to_expr() fallback ===
            if not self._validate_regular(result):
                return self.to_expr()
            return result
        return self.to_expr()

    @staticmethod
    def _validate_regular(expr: str) -> bool:
        """Regular Expression 유효성 검증"""
        import re
        if not expr or not expr.strip():
            return False
        lines = expr.split("\n")
        # 빈 줄 체크
        for line in lines:
            if not line.strip():
                return False
        # 마지막 줄(최종 수식)이 비어있으면 안됨
        final_line = lines[-1].strip()
        if not final_line:
            return False
        # 할당 줄(마지막 제외)은 세미콜론으로 끝나야 함
        defined_vars = set()
        for line in lines[:-1]:
            stripped = line.strip()
            if not stripped.endswith(";"):
                return False
            if "=" not in stripped:
                return False
            parts = stripped.rstrip(";").split("=", 1)
            if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
                return False
            defined_vars.add(parts[0].strip())
        # 최종 수식에서 참조하는 단일문자 변수가 정의돼 있는지 체크
        for var in defined_vars:
            pattern = r'(?<![a-zA-Z0-9_])' + re.escape(var) + r'(?![a-zA-Z0-9_])'
            if not re.search(pattern, final_line):
                return False  # 정의했는데 안 쓰이는 변수 = 에러
        # 최종 수식에서 쓰이는 짧은 변수(1~3글자)가 정의 안 된 건 아닌지 체크
        if defined_vars:
            tokens = re.findall(r'\b([a-z]{1,3})\b', final_line)
            for tok in tokens:
                if tok in ('abs', 'log', 'max', 'min', 'sum', 'nan', 'inf', 'not', 'and', 'or'):
                    continue
                if tok in defined_vars:
                    continue
                if len(tok) == 1 and tok.isalpha():
                    return False  # 단일문자 미정의 변수
        # 전체 괄호 밸런스 체크
        open_count = expr.count("(")
        close_count = expr.count(")")
        if open_count != close_count:
            return False
        # 빈 인자 함수 호출 체크 (예: rank(), abs())
        if re.search(r'\w+\(\s*\)', expr):
            return False
        # ── 추가 검증 (v2) ──
        # 빈 괄호 ()
        if '()' in expr:
            return False
        # trailing 연산자로 끝나는 줄
        for line in lines:
            s = line.rstrip(';').strip()
            if s and s[-1] in ('+', '-', '*', '/', '?', ':'):
                return False
        # leading 연산자로 시작하는 줄 (할당 제외)
        for line in lines:
            s = line.strip()
            if s and s[0] in ('*', '/', '?', ':'):
                return False
        # 연속 이항 연산자 (예: + +, * /, + *)
        if re.search(r'[+\-*/]\s*[+\-*/]', expr):
            # 단, 음수 리터럴 (-1 * -1) 같은 건 허용 — 연속 같은 연산자만 차단
            # 좀 더 정밀하게: 곱셈/나눗셈 뒤에 바로 곱셈/나눗셈은 확실히 에러
            if re.search(r'[*/]\s*[*/]', expr):
                return False
            if re.search(r'[+\-]\s*[+]', expr):
                return False
        # 불완전 삼항 연산자: ? 있으면 : 도 있어야 함
        q_count = expr.count('?')
        c_count = expr.count(':')
        if q_count != c_count:
            return False
        # 마지막 줄이 세미콜론으로 끝나면 안됨 (최종 수식은 세미콜론 없이)
        if final_line.endswith(';'):
            return False
        return True

    def depth(self) -> int:
        if not self.children:
            return 1
        return 1 + max(c.depth() for c in self.children)

    def node_count(self) -> int:
        return 1 + sum(c.node_count() for c in self.children)
    def operator_count(self) -> int:
        """BRAIN 기준 연산자 수 카운트 (field/number 제외, 함수·연산자만)"""
        if self.node_type in ("field", "number"):
            return 0
        if self.node_type == "block":
            return sum(c.operator_count() for c in self.children)
        if self.node_type == "assign":
            return sum(c.operator_count() for c in self.children)
        # unary, binary, ts_op, ts_op2, ternary, group_op → 자신 1 + 자식
        return 1 + sum(c.operator_count() for c in self.children)

    def simplify(self, max_ops: int = 60) -> "Node":
        """연산자 수가 max_ops 이하가 될 때까지 가장 깊은 서브트리를 leaf로 교체"""
        tree = copy.deepcopy(self)
        attempts = 0
        while tree.operator_count() > max_ops and attempts < 30:
            # 가장 깊은 non-leaf 노드를 찾아서 랜덤 필드로 교체
            all_n = tree.all_nodes()
            non_leaves = [n for n in all_n
                          if n.node_type not in ("field", "number", "block", "assign")
                          and n.children]
            if not non_leaves:
                break
            # depth가 가장 큰 노드 선택
            target = max(non_leaves, key=lambda n: n.depth())
            target.node_type = "field"
            target.value = random.choice(SAFE_FIELDS)
            target.children = []
            target.window = 0
            attempts += 1
        return tree


    def all_nodes(self) -> list["Node"]:
        nodes = [self]
        for c in self.children:
            nodes.extend(c.all_nodes())
        return nodes

    def all_fields(self) -> set[str]:
        if self.node_type == "field":
            return {self.value}
        result = set()
        for c in self.children:
            result |= c.all_fields()
        return result
    def structural_hash(self) -> str:
        """구조적 해시: 필드 + 연산자 구조만 해시, 숫자/윈도우 값 무시.
        window=2 vs window=5 같은 near-identical 변형을 동일하게 취급."""
        sig = self._structural_sig()
        return hashlib.md5(sig.encode()).hexdigest()

    def _structural_sig(self) -> str:
        """재귀적으로 구조 시그니처 생성 (숫자/윈도우 → 플레이스홀더)"""
        if self.node_type == "field":
            return f"F:{self.value}"
        elif self.node_type == "number":
            return "N"  # 모든 숫자를 동일하게 취급
        elif self.node_type == "unary":
            return f"U:{self.value}({self.children[0]._structural_sig()})"
        elif self.node_type == "binary":
            left = self.children[0]._structural_sig()
            right = self.children[1]._structural_sig()
            return f"B:{self.value}({left},{right})"
        elif self.node_type == "ts_op":
            return f"T:{self.value}({self.children[0]._structural_sig()},W)"
        elif self.node_type == "ts_op2":
            left = self.children[0]._structural_sig()
            right = self.children[1]._structural_sig()
            return f"T2:{self.value}({left},{right},W)"
        elif self.node_type == "ternary":
            c = self.children[0]._structural_sig()
            t = self.children[1]._structural_sig()
            f = self.children[2]._structural_sig()
            return f"IF({c},{t},{f})"
        elif self.node_type == "group_op":
            return f"G:{self.value}({self.children[0]._structural_sig()},{self.var_name})"
        elif self.node_type == "assign":
            return f"A:{self.var_name}={self.children[0]._structural_sig()}"
        elif self.node_type == "block":
            parts = [c._structural_sig() for c in self.children]
            return f"BLK[{';'.join(parts)}]"
        return f"?:{self.value}"


    @property
    def is_multiline(self) -> bool:
        return self.node_type == "block"


# ============================================================
# 트리 생성
# ============================================================

def rand_field(groups: list[str] | None = None) -> Node:
    if groups:
        pool = []
        for g in groups:
            pool.extend(FIELD_GROUPS.get(g, []))
    else:
        r = random.random()
        if r < 0.45:
            pool = SAFE_FIELDS
        elif r < 0.70:
            pool = FUNDAMENTAL_FIELDS
        elif r < 0.85:
            pool = ANALYST_FIELDS + MODEL_FIELDS + RATIO_FIELDS
        else:
            # 확장 데이터셋 (sentiment, short interest, option)
            pool = SENTIMENT_FIELDS + SHORT_INTEREST_FIELDS + OPTION_FIELDS
            if not pool:
                pool = SAFE_FIELDS
    return Node("field", random.choice(pool))


def rand_window(short: bool = False) -> int:
    return random.choice(SHORT_WINDOWS if short else WINDOWS)


def rand_tree(max_depth: int = 4, field_groups: list[str] | None = None) -> Node:
    """랜덤 수식 트리 생성 (FastExpression)"""
    if max_depth <= 1:
        if random.random() < 0.92:
            return rand_field(field_groups)
        return Node("number", str(round(random.uniform(0.01, 2.0), 2)))

    r = random.random()
    if r < 0.10:
        return rand_field(field_groups)
    elif r < 0.25:
        return Node("unary", random.choice(UNARY_OPS),
                     [rand_tree(max_depth - 1, field_groups)])
    elif r < 0.48:
        op = random.choice(TS_UNARY_OPS)
        return Node("ts_op", op,
                     [rand_tree(max_depth - 1, field_groups)], rand_window())
    elif r < 0.68:
        op = random.choice(BINARY_OPS)
        left = rand_tree(max_depth - 1, field_groups)
        right = rand_tree(max_depth - 1, field_groups)
        if op == "/":
            right = Node("binary", "+",
                         [Node("unary", "abs", [right]),
                          Node("number", "0.000001")])
        return Node("binary", op, [left, right])
    elif r < 0.82:
        op = random.choice(TS_BINARY_OPS)
        return Node("ts_op2", op, [
            rand_tree(max_depth - 1, field_groups),
            rand_tree(max_depth - 1, field_groups),
        ], rand_window())
    elif r < 0.92:
        # 조건부 로직 (ternary)
        return rand_ternary(max_depth - 1, field_groups)
    else:
        # group 연산자
        return rand_group_op(max_depth - 1, field_groups)


def rand_ternary(max_depth: int = 3, field_groups: list[str] | None = None) -> Node:
    """조건부 수식: (condition > 0) ? true_expr : false_expr"""
    cond = Node("binary", random.choice(COMPARE_OPS), [
        rand_tree(max_depth, field_groups),
        Node("number", str(round(random.uniform(-0.5, 0.5), 2))),
    ])
    true_val = rand_tree(max_depth, field_groups)
    false_val = rand_tree(max_depth, field_groups)
    return Node("ternary", "?:", [cond, true_val, false_val])


def rand_group_op(max_depth: int = 3, field_groups: list[str] | None = None) -> Node:
    """그룹 연산자: group_rank(expr, sector) 등"""
    ops = ["group_rank", "group_zscore", "group_neutralize"]
    groups = ["sector", "industry", "subindustry"]
    op = random.choice(ops)
    group = random.choice(groups)
    child = rand_tree(max_depth, field_groups)
    return Node("group_op", op, [child], var_name=group)


def rand_multiline(max_depth: int = 5, num_vars: int = None,
                   field_groups: list[str] | None = None) -> Node:
    """
    멀티라인 Regular Expression 생성.
    여러 중간 변수를 정의하고 최종 알파를 조합.
    """
    if num_vars is None:
        num_vars = random.randint(2, 5)

    # BRAIN Regular Expression 변수명: 한 글자 알파벳 사용
    all_var_names = list("abcdefghijklmnopqrstuvwxyz")
    var_names = all_var_names[:num_vars]
    children = []

    # 각 변수에 서로 다른 시그널 할당
    signal_types = _pick_diverse_signals(num_vars, max_depth, field_groups)
    for var, signal_tree in zip(var_names, signal_types):
        assign = Node("assign", "", [signal_tree], var_name=var)
        children.append(assign)

    # 최종 조합: 가중합 또는 조건부
    if random.random() < 0.6:
        # 가중합
        final = _weighted_combination(var_names)
    elif random.random() < 0.7:
        # 조건부 조합
        final = _conditional_combination(var_names)
    else:
        # 비선형 상호작용
        final = _interaction_combination(var_names)

    children.append(final)
    return Node("block", "", children)


def _pick_diverse_signals(n: int, max_depth: int,
                          field_groups: list[str] | None) -> list[Node]:
    """서로 다른 카테고리의 시그널을 생성하여 다양성 확보"""
    categories = [
        ["price", "return"],       # 모멘텀/반전
        ["fundamental"],           # 밸류
        ["volume"],                # 유동성
        ["analyst"],               # 애널리스트
        ["model"],                 # 베타/상관
        ["sentiment"],             # 뉴스 센티먼트
        ["short_interest"],        # 공매도
        ["option"],                # 옵션
        ["ratio"],                 # 비율
    ]
    random.shuffle(categories)
    signals = []
    for i in range(n):
        cat = categories[i % len(categories)]
        tree = rand_tree(max_depth=max_depth, field_groups=cat)
        # 랭킹 래핑
        if random.random() < 0.7:
            tree = Node("unary", random.choice(["rank", "zscore"]), [tree])
        signals.append(tree)
    return signals


def _weighted_combination(var_names: list[str]) -> Node:
    """변수들의 가중합: w1*s1 + w2*s2 + ..."""
    weights = [round(random.uniform(0.1, 1.0), 2) for _ in var_names]
    total = sum(weights)
    weights = [round(w / total, 2) for w in weights]

    terms = []
    for var, w in zip(var_names, weights):
        term = Node("binary", "*", [
            Node("number", str(w)),
            Node("field", var),
        ])
        terms.append(term)

    result = terms[0]
    for t in terms[1:]:
        result = Node("binary", "+", [result, t])

    return Node("unary", random.choice(["rank", "zscore", "reverse"]), [result])


def _conditional_combination(var_names: list[str]) -> Node:
    """조건부 조합: 모든 변수를 사용하는 중첩 삼항"""
    if len(var_names) < 3:
        return _weighted_combination(var_names)
    # 중첩 삼항으로 모든 변수 사용
    # if a > 0 then b else (if c > 0 then d else e) ...
    result = Node("field", var_names[-1])
    for i in range(len(var_names) - 2, 0, -1):
        cond = Node("binary", ">", [Node("field", var_names[i - 1]), Node("number", "0")])
        result = Node("ternary", "?:", [
            cond,
            Node("field", var_names[i]),
            result,
        ])
    return result


def _interaction_combination(var_names: list[str]) -> Node:
    """비선형 상호작용: 모든 변수를 곱셈/덧셈 체인으로 사용"""
    if len(var_names) < 2:
        return _weighted_combination(var_names)
    # a * b + c * d + e ... (모든 변수 사용)
    result = Node("binary", "*", [
        Node("field", var_names[0]),
        Node("field", var_names[1]),
    ])
    for v in var_names[2:]:
        term = Node("binary", "*", [
            Node("field", v),
            Node("number", str(round(random.uniform(0.2, 1.0), 2))),
        ])
        result = Node("binary", "+", [result, term])
    return Node("unary", "rank", [result])


# ============================================================
# 유전 연산자
# ============================================================

def crossover(p1: Node, p2: Node) -> Node:
    """교배: 두 부모 트리에서 서브트리 교환"""
    child = copy.deepcopy(p1)
    donor = copy.deepcopy(p2)

    c_nodes = [n for n in child.all_nodes() if n.children]
    d_nodes = [n for n in donor.all_nodes() if n.children]

    if not c_nodes or not d_nodes:
        return child

    target = random.choice(c_nodes)
    source = random.choice(d_nodes)

    idx = random.randrange(len(target.children))
    s_idx = random.randrange(len(source.children))
    target.children[idx] = copy.deepcopy(source.children[s_idx])

    return child if child.depth() <= 10 else copy.deepcopy(p1)


def mutate(node: Node, intensity: float = 1.0) -> Node:
    """변이: 트리의 일부를 변경"""
    tree = copy.deepcopy(node)
    nodes = tree.all_nodes()
    if not nodes:
        return tree

    target = random.choice(nodes)
    r = random.random()

    if r < 0.12 * intensity and target.node_type == "field":
        target.value = random.choice(
            ALL_FIELDS_FULL if random.random() < 0.3 else ALL_FIELDS_EXT)
    elif r < 0.25 * intensity and target.window > 0:
        target.window = rand_window()
    elif r < 0.38 * intensity and target.node_type == "unary":
        target.value = random.choice(UNARY_OPS)
    elif r < 0.50 * intensity and target.node_type in ("ts_op", "ts_op2"):
        if target.node_type == "ts_op":
            target.value = random.choice(TS_UNARY_OPS)
        else:
            target.value = random.choice(TS_BINARY_OPS)
    elif r < 0.65 * intensity and target.children:
        idx = random.randrange(len(target.children))
        target.children[idx] = rand_tree(max_depth=3)
    elif r < 0.80 * intensity:
        # 조건부 래핑
        if target.depth() < 7 and random.random() < 0.3:
            inner = copy.deepcopy(target)
            cond = Node("binary", ">", [
                rand_tree(max_depth=2), Node("number", "0")])
            alt = rand_tree(max_depth=2)
            new = Node("ternary", "?:", [cond, inner, alt])
            target.node_type = new.node_type
            target.value = new.value
            target.children = new.children
            target.window = new.window
        else:
            # 연산자 래핑
            if target.depth() < 7:
                wrap = random.choice(["rank", "zscore", "ts_rank", "ts_mean"])
                inner = copy.deepcopy(target)
                if wrap in TS_UNARY_OPS:
                    new = Node("ts_op", wrap, [inner], rand_window())
                else:
                    new = Node("unary", wrap, [inner])
                target.node_type = new.node_type
                target.value = new.value
                target.children = new.children
                target.window = new.window
    else:
        # 서브트리 교체
        if target.children:
            idx = random.randrange(len(target.children))
            target.children[idx] = rand_tree(max_depth=2)

    return tree if tree.depth() <= 10 else node


def micro_mutate(node: Node) -> Node:
    """미세 변이: 윈도우 크기만 ±1~2 조정"""
    tree = copy.deepcopy(node)
    ts_nodes = [n for n in tree.all_nodes() if n.window > 0]
    if not ts_nodes:
        return tree
    target = random.choice(ts_nodes)
    delta = random.choice([-2, -1, 1, 2])
    target.window = max(2, target.window + delta)
    return tree


# ============================================================
# 고급 유전 연산자
# ============================================================

def de_crossover(target: Node, donor1: Node, donor2: Node,
                 F: float = 0.7) -> Node:
    """DE 스타일 교배: donor1과 donor2의 차이를 target에 이식"""
    child = copy.deepcopy(target)
    d1_nodes = donor1.all_nodes()
    d2_nodes = donor2.all_nodes()

    diff_subtrees = []
    for n1 in d1_nodes:
        if n1.children:
            is_different = True
            for n2 in d2_nodes:
                if n1.value == n2.value and n1.node_type == n2.node_type:
                    is_different = False
                    break
            if is_different:
                diff_subtrees.append(n1)

    if not diff_subtrees:
        diff_subtrees = [n for n in d1_nodes if n.children]
    if not diff_subtrees:
        return child

    c_nodes = [n for n in child.all_nodes() if n.children]
    if not c_nodes:
        return child

    if random.random() < F:
        inject = random.choice(diff_subtrees)
        target_node = random.choice(c_nodes)
        idx = random.randrange(len(target_node.children))
        target_node.children[idx] = copy.deepcopy(inject)

    return child if child.depth() <= 10 else copy.deepcopy(target)


def semantic_crossover(p1: Node, p2: Node) -> Node:
    """의미적 교배: 필드가 다른 서브트리끼리 교배"""
    child = copy.deepcopy(p1)
    donor = copy.deepcopy(p2)

    c_nodes = [n for n in child.all_nodes() if n.children]
    d_nodes = [n for n in donor.all_nodes() if n.children]

    if not c_nodes or not d_nodes:
        return child

    best_pair = None
    best_diff = -1

    for _ in range(min(10, len(c_nodes) * len(d_nodes))):
        cn = random.choice(c_nodes)
        dn = random.choice(d_nodes)
        c_fields = cn.all_fields()
        d_fields = dn.all_fields()
        if not c_fields or not d_fields:
            continue
        union = len(c_fields | d_fields)
        inter = len(c_fields & d_fields)
        diff = 1.0 - (inter / union) if union > 0 else 0
        if diff > best_diff:
            best_diff = diff
            best_pair = (cn, dn)

    if best_pair:
        cn, dn = best_pair
        idx = random.randrange(len(cn.children))
        s_idx = random.randrange(len(dn.children))
        cn.children[idx] = copy.deepcopy(dn.children[s_idx])

    return child if child.depth() <= 10 else copy.deepcopy(p1)


def headless_chicken_crossover(parent: Node) -> Node:
    """Headless Chicken 교배: 부모와 랜덤 트리를 교배"""
    chicken = rand_tree(max_depth=3)
    return crossover(parent, chicken)


def hoist_mutation(node: Node) -> Node:
    """Hoist 변이: 서브트리를 루트로 승격"""
    nodes = node.all_nodes()
    internal = [n for n in nodes if n.children and n is not node]
    if not internal:
        return copy.deepcopy(node)
    chosen = random.choice(internal)
    return copy.deepcopy(chosen)


def shrink_mutation(node: Node) -> Node:
    """Shrink 변이: 내부 노드를 리프로 교체"""
    tree = copy.deepcopy(node)
    internal = [n for n in tree.all_nodes() if n.children]
    if not internal:
        return tree
    target = random.choice(internal)
    fields = list(target.all_fields())
    if fields:
        replacement = Node("field", random.choice(fields))
    else:
        replacement = rand_field()
    target.node_type = replacement.node_type
    target.value = replacement.value
    target.children = replacement.children
    target.window = replacement.window
    return tree


def multiline_crossover(p1: Node, p2: Node) -> Node:
    """멀티라인 블록 간 교배: 변수 정의를 교환"""
    if not p1.is_multiline or not p2.is_multiline:
        return crossover(p1, p2)

    child = copy.deepcopy(p1)
    donor = copy.deepcopy(p2)

    # assign 노드만 추출
    c_assigns = [c for c in child.children if c.node_type == "assign"]
    d_assigns = [c for c in donor.children if c.node_type == "assign"]

    if c_assigns and d_assigns:
        # 랜덤 변수 하나를 donor의 것으로 교체
        idx = random.randrange(len(c_assigns))
        d_idx = random.randrange(len(d_assigns))
        c_assigns[idx].children = copy.deepcopy(d_assigns[d_idx].children)

    return child


def multiline_mutate(node: Node) -> Node:
    """멀티라인 블록 변이: 변수 추가/제거/수정"""
    if not node.is_multiline:
        return mutate(node)

    tree = copy.deepcopy(node)
    assigns = [c for c in tree.children if c.node_type == "assign"]
    r = random.random()

    if r < 0.4 and assigns:
        # 기존 변수의 수식 변이
        target = random.choice(assigns)
        target.children[0] = mutate(target.children[0])
    elif r < 0.55 and len(assigns) < 6:
        # 새 변수 추가 + 최종 수식에 반영
        all_var_names = list("abcdefghijklmnopqrstuvwxyz")
        used_vars = [a.var_name for a in assigns]
        available = [v for v in all_var_names if v not in used_vars]
        if available:
            new_var = available[0]
            new_signal = rand_tree(max_depth=3)
            if random.random() < 0.7:
                new_signal = Node("unary", random.choice(["rank", "zscore"]),
                                  [new_signal])
            new_assign = Node("assign", "", [new_signal], var_name=new_var)
            tree.children.insert(-1, new_assign)
            # 최종 수식에 새 변수 추가 (기존 + new_var)
            if tree.children:
                last = tree.children[-1]
                if last.node_type != "assign":
                    w = round(random.uniform(0.1, 0.5), 2)
                    weighted_new = Node("binary", "*", [
                        Node("number", str(w)),
                        Node("field", new_var),
                    ])
                    tree.children[-1] = Node("binary", "+", [last, weighted_new])
    elif r < 0.75 and len(assigns) > 2:
        # 변수 제거 + 최종 수식 재구성
        remove_idx = random.randrange(len(assigns))
        removed_var = assigns[remove_idx].var_name
        tree.children.remove(assigns[remove_idx])
        # 남은 변수들로 최종 수식 재구성
        remaining_assigns = [c for c in tree.children if c.node_type == "assign"]
        remaining_vars = [a.var_name for a in remaining_assigns]
        if remaining_vars:
            tree.children[-1] = _weighted_combination(remaining_vars)
    else:
        # 최종 조합 수식 변이 (모든 변수 사용 보장)
        if tree.children and assigns:
            var_names = [a.var_name for a in assigns]
            combo_type = random.random()
            if combo_type < 0.5:
                tree.children[-1] = _weighted_combination(var_names)
            elif combo_type < 0.75:
                tree.children[-1] = _conditional_combination(var_names)
            else:
                tree.children[-1] = _interaction_combination(var_names)

    return tree
