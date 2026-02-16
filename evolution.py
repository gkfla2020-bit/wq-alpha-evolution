"""
7라운드 진화 엔진 (v3 — 고급 GA 기법 통합)

핵심 기법:
- Island Model: 4개 섬 독립 진화 + 주기적 이주 (ring topology)
- ε-Lexicase Selection: 다목적 GP에 최적화된 부모 선택
- Differential Evolution 변이: DE/rand/1 스타일 차분 교배
- SHADE 적응적 파라미터: 성공 이력 기반 F, CR 자동 조정
- MAP-Elites 아카이브: (Sharpe구간 × Turnover구간) 행동 공간 다양성
- Lexicographic Parsimony Pressure: 동일 적합도 시 짧은 수식 선호
- Semantic Crossover: 필드 다양성 기반 의미적 교배
- Hoist/Shrink 변이: 블로트 제어
- 적응적 연산자 선택 (Adaptive Operator Selection): 성공률 기반 연산자 확률 조정
"""

import random
import copy
import json
import os
import math
from datetime import datetime
from collections import defaultdict, deque


# ============================================================
# 커스텀 예외
# ============================================================
class RegionUnavailableError(Exception):
    """BRAIN에서 해당 리전/유니버스 조합을 지원하지 않을 때"""
    pass


# ============================================================
# LRU 캐시 (메모리 누수 방지)
# ============================================================

class LRUSet:
    """최대 크기 제한이 있는 set — 오래된 항목 자동 제거"""
    __slots__ = ["_max", "_data", "_order"]

    def __init__(self, max_size: int = 50_000):
        self._max = max_size
        self._data: dict[str, bool] = {}
        self._order: deque[str] = deque()

    def __contains__(self, item: str) -> bool:
        return item in self._data

    def add(self, item: str):
        if item in self._data:
            return
        if len(self._data) >= self._max:
            oldest = self._order.popleft()
            self._data.pop(oldest, None)
        self._data[item] = True
        self._order.append(item)

    def update(self, items):
        for item in items:
            self.add(item)

    def clear(self):
        self._data.clear()
        self._order.clear()

    def __len__(self) -> int:
        return len(self._data)

from alpha_ast import (
    Node, rand_tree, rand_multiline, crossover, mutate, micro_mutate,
    de_crossover, semantic_crossover, headless_chicken_crossover,
    hoist_mutation, shrink_mutation, multiline_crossover, multiline_mutate,
)
from strategies import StrategySeeds
from brain_api import BrainAPI
from evaluator import AlphaEvaluator
from pattern_learner import PatternLearner
from surrogate import SurrogateModel
from field_explorer import FieldExplorer
from config import (
    ROUND_CONFIGS, PARAM_RANGES,
    SEARCH_SPACES, MAX_SELF_CORRELATION,
    REGION_CONFIGS, DELAY0_OVERRIDES,
)


# ============================================================
# 개체
# ============================================================

class Individual:
    __slots__ = [
        "tree", "expression", "settings", "metrics", "iqc_score",
        "alpha_id", "simulated", "submitted", "generation", "round_num",
        "pareto_rank", "crowding_distance", "age", "island_id",
        "birth_operator", "is_multiline",
    ]

    def __init__(self, tree: Node, settings: dict):
        self.tree = tree
        # ── 연산자 수 64개 제한 (BRAIN hard limit) ──
        MAX_OPS = 64
        if tree.operator_count() > MAX_OPS:
            tree = tree.simplify(max_ops=MAX_OPS - 4)  # 여유분 4
            self.tree = tree
        # 멀티라인이면 Regular Expression, 아니면 FastExpression
        if tree.is_multiline:
            expr = tree.to_regular()
            # to_regular()가 validation 실패로 to_expr() fallback 했으면
            # 한 줄 수식이 됨 (is_multiline은 node_type 기반 자동 판단)
            self.expression = expr
        else:
            self.expression = tree.to_expr()
        # ── simplify 후에도 expression 기준으로 재검증 ──
        op_count = self._count_expression_ops(self.expression)
        if op_count > MAX_OPS:
            # 트리 기반 simplify로도 안 되면 단순 수식으로 대체
            self.tree = rand_tree(max_depth=2)
            self.expression = self.tree.to_expr()
        self.settings = settings
        self.metrics: dict | None = None
        self.iqc_score: float = 0.0
        self.alpha_id: str | None = None
        self.simulated: bool = False
        self.submitted: bool = False
        self.generation: int = 0
        self.round_num: int = 0
        self.pareto_rank: int = 999
        self.crowding_distance: float = 0.0
        self.age: int = 0
        self.island_id: int = 0
        self.birth_operator: str = "random"
        self.is_multiline: bool = self.tree.is_multiline
    @staticmethod
    def _count_expression_ops(expr: str) -> int:
        """Expression 문자열에서 BRAIN 기준 연산자 수 추정"""
        import re
        count = 0
        # 함수 호출: word( 패턴
        count += len(re.findall(r'[a-zA-Z_]\w*\s*\(', expr))
        # 이항 연산자: +, -, *, /
        count += len(re.findall(r'(?<=[)\w\d])\s*[+\-*/]\s*(?=[(\w])', expr))
        # 삼항 연산자: ? :
        count += expr.count('?')
        return count

    def evaluate(self):
        if self.metrics:
            try:
                delay = self.settings.get("delay", 1)
                raw = AlphaEvaluator.compute_iqc_score(
                    self.metrics, delay, expression=self.expression,
                )
                nc = self.tree.node_count()
                penalty = 1.0 / (1.0 + math.exp(-0.3 * (nc - 20)))
                self.iqc_score = max(0, float(raw) * (1.0 - 0.15 * float(penalty)))
            except (TypeError, ValueError):
                self.iqc_score = 0.0

    def is_submittable(self) -> bool:
        if not self.metrics:
            return False
        passed, _ = AlphaEvaluator.is_submittable(
            self.metrics, self.settings.get("delay", 1),
        )
        return passed

    @property
    def objectives(self) -> tuple[float, ...]:
        """다목적: (Sharpe↑, -Turnover↑, Fitness↑, -Complexity↑)"""
        if not self.metrics:
            return (0.0, -1.0, 0.0, 0.0)
        return (
            float(self.metrics.get("sharpe") or 0),
            -float(self.metrics.get("turnover") or 1),
            float(self.metrics.get("fitness") or 0),
            -self.tree.node_count() * 0.01,
        )

    @property
    def behavior_descriptor(self) -> tuple[int, int]:
        """MAP-Elites 행동 기술자: (Sharpe 구간, Turnover 구간)"""
        if not self.metrics:
            return (0, 0)
        sharpe = float(self.metrics.get("sharpe") or 0)
        turnover = float(self.metrics.get("turnover") or 1)
        # Sharpe: 10구간 (-1~4 → 0~9)
        s_bin = max(0, min(9, int((sharpe + 1) * 2)))
        # Turnover: 5구간 (0~1 → 0~4)
        t_bin = max(0, min(4, int(turnover * 5)))
        return (s_bin, t_bin)


# ============================================================
# NSGA-II 다목적 최적화 유틸
# ============================================================

def _dominates(a: tuple, b: tuple) -> bool:
    dominated = False
    for ai, bi in zip(a, b):
        if ai < bi:
            return False
        if ai > bi:
            dominated = True
    return dominated


def _fast_non_dominated_sort(pop: list[Individual]) -> list[list[Individual]]:
    S = defaultdict(list)
    n = defaultdict(int)
    fronts: list[list[Individual]] = [[]]

    for p in pop:
        for q in pop:
            if p is q:
                continue
            if _dominates(p.objectives, q.objectives):
                S[id(p)].append(q)
            elif _dominates(q.objectives, p.objectives):
                n[id(p)] += 1
        if n[id(p)] == 0:
            p.pareto_rank = 0
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        next_front = []
        for p in fronts[i]:
            for q in S[id(p)]:
                n[id(q)] -= 1
                if n[id(q)] == 0:
                    q.pareto_rank = i + 1
                    next_front.append(q)
        i += 1
        fronts.append(next_front)

    return [f for f in fronts if f]


def _crowding_distance(front: list[Individual]):
    n = len(front)
    if n <= 2:
        for ind in front:
            ind.crowding_distance = float("inf")
        return

    for ind in front:
        ind.crowding_distance = 0.0

    num_obj = len(front[0].objectives)
    for m in range(num_obj):
        front.sort(key=lambda x: x.objectives[m])
        front[0].crowding_distance = float("inf")
        front[-1].crowding_distance = float("inf")

        val_last = float(front[-1].objectives[m] or 0)
        val_first = float(front[0].objectives[m] or 0)
        obj_range = val_last - val_first
        if obj_range < 1e-12:
            continue

        for i in range(1, n - 1):
            val_next = float(front[i + 1].objectives[m] or 0)
            val_prev = float(front[i - 1].objectives[m] or 0)
            front[i].crowding_distance += (val_next - val_prev) / obj_range


def _structural_distance(a: Node, b: Node, max_depth: int = 4) -> float:
    if max_depth <= 0:
        return 0.0
    dist = 0.0
    if a.node_type != b.node_type:
        dist += 1.0
    elif a.value != b.value:
        dist += 0.5
    if a.window != b.window and (a.window > 0 or b.window > 0):
        dist += 0.3
    max_children = max(len(a.children), len(b.children))
    if max_children > 0:
        child_dist = 0.0
        for i in range(max_children):
            if i < len(a.children) and i < len(b.children):
                child_dist += _structural_distance(
                    a.children[i], b.children[i], max_depth - 1,
                )
            else:
                child_dist += 1.0
        dist += child_dist / max_children
    return min(1.0, dist / 2.0)


# ============================================================
# ε-Lexicase Selection
# ============================================================

def _epsilon_lexicase_select(pop: list[Individual], epsilon: float = 0.1) -> Individual:
    """
    ε-Lexicase Selection: GP 심볼릭 회귀에서 NSGA-II보다 우수한 선택 방법.
    각 목적 함수를 랜덤 순서로 하나씩 필터링하되,
    ε 범위 내의 개체는 통과시킴 → 다양성 보존 + 전문가 선택
    """
    candidates = [ind for ind in pop if ind.simulated and ind.metrics]
    if not candidates:
        return random.choice(pop)

    # 목적 함수 인덱스 셔플
    obj_indices = list(range(4))  # Sharpe, -Turnover, Fitness, -Complexity
    random.shuffle(obj_indices)

    for obj_idx in obj_indices:
        if len(candidates) <= 1:
            break

        # 현재 목적에서 최고값
        best_val = max(c.objectives[obj_idx] for c in candidates)

        # ε 범위 내 개체만 남김
        candidates = [
            c for c in candidates
            if c.objectives[obj_idx] >= best_val - epsilon
        ]

    return random.choice(candidates)


# ============================================================
# SHADE 적응적 파라미터 메모리
# ============================================================

class SHADEMemory:
    """
    SHADE (Success-History based Adaptive DE) 파라미터 메모리.
    성공한 F, CR 값을 기록하고, Lehmer 평균으로 다음 세대 파라미터 생성.
    """

    def __init__(self, H: int = 10):
        self.H = H  # 메모리 크기
        self.M_F = [0.5] * H  # F 메모리
        self.M_CR = [0.5] * H  # CR 메모리
        self.k = 0  # 현재 인덱스

    def sample_F(self) -> float:
        """코시 분포에서 F 샘플링 (무한루프 방지)"""
        mu = random.choice(self.M_F)
        for _ in range(100):
            f = mu + random.gauss(0, 0.1) * math.tan(math.pi * (random.random() - 0.5))
            if f > 0:
                return min(1.0, f)
        return max(0.1, min(1.0, abs(mu)))

    def sample_CR(self) -> float:
        """정규 분포에서 CR 샘플링"""
        mu = random.choice(self.M_CR)
        cr = random.gauss(mu, 0.1)
        return max(0.0, min(1.0, cr))

    def update(self, success_F: list[float], success_CR: list[float],
               improvements: list[float]):
        """성공한 파라미터로 메모리 업데이트 (가중 Lehmer 평균)"""
        if not success_F:
            return

        total_imp = sum(improvements)
        if total_imp <= 0:
            return

        weights = [imp / total_imp for imp in improvements]

        # 가중 Lehmer 평균 (큰 개선에 더 큰 가중치)
        wf2 = sum(w * f * f for w, f in zip(weights, success_F))
        wf1 = sum(w * f for w, f in zip(weights, success_F))
        self.M_F[self.k] = wf2 / wf1 if wf1 > 0 else 0.5

        # 가중 산술 평균
        self.M_CR[self.k] = sum(w * cr for w, cr in zip(weights, success_CR))

        self.k = (self.k + 1) % self.H


# ============================================================
# MAP-Elites 아카이브
# ============================================================

class MAPElitesArchive:
    """
    MAP-Elites: (Sharpe구간 × Turnover구간) 행동 공간에서
    각 셀의 최고 개체만 유지 → 구조적으로 다양한 고품질 해 보존
    """

    def __init__(self, sharpe_bins: int = 10, turnover_bins: int = 5):
        self.sharpe_bins = sharpe_bins
        self.turnover_bins = turnover_bins
        self.grid: dict[tuple[int, int], Individual] = {}

    def try_add(self, ind: Individual) -> bool:
        """셀에 추가 시도. 기존보다 좋으면 교체."""
        key = ind.behavior_descriptor
        if key not in self.grid or ind.iqc_score > self.grid[key].iqc_score:
            self.grid[key] = ind
            return True
        return False

    def sample(self, n: int) -> list[Individual]:
        """아카이브에서 n개 랜덤 샘플"""
        items = list(self.grid.values())
        if not items:
            return []
        return random.sample(items, min(n, len(items)))

    def coverage(self) -> float:
        """아카이브 커버리지 (채워진 셀 비율)"""
        total = self.sharpe_bins * self.turnover_bins
        return len(self.grid) / total

    @property
    def size(self) -> int:
        return len(self.grid)

    def best_per_cell(self) -> list[Individual]:
        return list(self.grid.values())


# ============================================================
# Adaptive Operator Selection (AOS)
# ============================================================

class AdaptiveOperatorSelector:
    """
    적응적 연산자 선택: 각 유전 연산자의 성공률을 추적하고
    성공률에 비례하여 연산자 선택 확률을 동적으로 조정.
    Upper Confidence Bound (UCB) 기반.
    """

    def __init__(self, operators: list[str], window: int = 50):
        self.operators = operators
        self.window = window
        self.rewards: dict[str, list[float]] = {op: [] for op in operators}
        self.counts: dict[str, int] = {op: 0 for op in operators}
        self.total_count: int = 0

    def select(self) -> str:
        """UCB1 기반 연산자 선택"""
        # 모든 연산자 최소 1회 사용
        for op in self.operators:
            if self.counts[op] == 0:
                return op

        # UCB1 점수 계산
        best_op = self.operators[0]
        best_ucb = -float("inf")

        for op in self.operators:
            recent = self.rewards[op][-self.window:]
            avg_reward = sum(recent) / len(recent) if recent else 0
            exploration = math.sqrt(2 * math.log(self.total_count) / self.counts[op])
            ucb = avg_reward + 0.5 * exploration

            if ucb > best_ucb:
                best_ucb = ucb
                best_op = op

        return best_op

    def update(self, operator: str, reward: float):
        """연산자 보상 업데이트"""
        if operator not in self.rewards:
            return  # 미등록 연산자 (diversity_inject 등) 무시
        self.rewards[operator].append(reward)
        self.counts[operator] += 1
        self.total_count += 1

        # 윈도우 초과 시 오래된 기록 제거
        if len(self.rewards[operator]) > self.window * 2:
            self.rewards[operator] = self.rewards[operator][-self.window:]

    def get_stats(self) -> dict[str, float]:
        """각 연산자의 평균 보상"""
        stats = {}
        for op in self.operators:
            recent = self.rewards[op][-self.window:]
            stats[op] = sum(recent) / len(recent) if recent else 0
        return stats


# ============================================================
# Island (섬)
# ============================================================

class Island:
    """
    Island Model의 개별 섬.
    각 섬은 독립적인 개체군 + 자체 SHADE 메모리 + 자체 AOS를 가짐.
    """

    def __init__(self, island_id: int, population: list[Individual],
                 shade: SHADEMemory, aos: AdaptiveOperatorSelector):
        self.island_id = island_id
        self.population = population
        self.shade = shade
        self.aos = aos
        self.best_score: float = 0.0
        self.stagnation: int = 0
        self.best_history: list[float] = []
        self.frozen: bool = False  # early stopping 플래그

    def update_best(self):
        evaluated = [ind for ind in self.population if ind.simulated and ind.metrics]
        if evaluated:
            best = max(evaluated, key=lambda x: x.iqc_score)
            self.best_history.append(best.iqc_score)
            if best.iqc_score > self.best_score + 0.01:
                self.best_score = best.iqc_score
                self.stagnation = 0
            else:
                self.stagnation += 1

    def should_skip_eval(self) -> bool:
        """3세대 연속 개선 없고 best_score < 1.0이면 평가 스킵 → 카타클리즘 유도"""
        if len(self.best_history) < 3:
            return False
        recent = self.best_history[-3:]
        delta = max(recent) - min(recent)
        return delta < 0.05 and self.best_score < 1.0


# ============================================================
# 진화 엔진 v3
# ============================================================

class EvolutionEngine:

    # 유전 연산자 목록 (AOS가 추적)
    GENETIC_OPS = [
        "crossover",
        "semantic_crossover",
        "de_crossover",
        "headless_chicken",
        "mutate",
        "micro_mutate",
        "hoist",
        "shrink",
        "multiline_crossover",
        "multiline_mutate",
    ]

    NUM_ISLANDS = 4
    MIGRATION_INTERVAL = 2  # 2세대마다 이주
    MIGRATION_SIZE = 3      # 이주 개체 수

    def __init__(self, api: BrainAPI):
        self.api = api
        self.evaluator = AlphaEvaluator()
        self.strategies = StrategySeeds.all_strategies()

        # 전체 상태
        self.hall_of_fame: list[Individual] = []
        self.near_misses: list[Individual] = []  # 아쉽게 탈락한 알파 (0.5 < score < 1.5)
        self.pareto_archive: list[Individual] = []
        self.map_elites = MAPElitesArchive()
        self.submitted_alphas: list[Individual] = []
        self.seen_exprs: LRUSet = LRUSet(50_000)
        self.round_history: list[dict] = []

        # SHADE 글로벌 메모리
        self.shade = SHADEMemory(H=15)

        # 적응적 연산자 선택
        self.aos = AdaptiveOperatorSelector(self.GENETIC_OPS, window=80)

        # SA 온도
        self._temperature: float = 1.0

        # 라운드 이어서 하기 (체크포인트에서 복원)
        self.resume_round: int | None = None
        self.resume_region: str | None = None

        # v4 신규 모듈
        self.pattern_learner = PatternLearner()
        self.surrogate = SurrogateModel(min_samples=30)
        self.field_explorer = FieldExplorer()

        # 결과 저장
        self.results_dir = "results"
        os.makedirs(self.results_dir, exist_ok=True)

        # 이전 결과 자동 로딩
        self._load_previous()

        # 패턴 학습기에 기존 데이터 주입
        if self.hall_of_fame:
            hof_data = [
                {"expression": ind.expression, "iqc_score": ind.iqc_score}
                for ind in self.hall_of_fame
            ]
            self.pattern_learner.analyze(hof_data)
            stats = self.pattern_learner.get_stats()
            if stats["total_analyzed"] > 0:
                print(f"  🧠 패턴 학습: {stats['total_analyzed']}개 분석 | "
                      f"필드 {stats['unique_fields']}종 | 연산자 {stats['unique_operators']}종")

        # 필드 탐색기 초기화
        if self.field_explorer.load_fields():
            fs = self.field_explorer.get_stats()
            print(f"  🔍 필드 탐색기: {fs['total_fields']}개 필드 로드 | "
                  f"{fs['categories']}개 카테고리")

        # Self-Corr 사전 필터 캐시
        self._known_field_sigs: set[frozenset] = set()
        self._known_sigs_version: int = 0  # HoF/submitted 변경 추적

        # Structural dedup: 필드+연산자 구조 해시 (window/constant 무시)
        self._seen_structures: LRUSet = LRUSet(30_000)

    def _load_previous(self):
        """이전 실행 결과 전체에서 명예의 전당 + MAP-Elites + 파레토 + AOS 복원"""
        import glob
        files = sorted(glob.glob(os.path.join(self.results_dir, "evolution_*.json")))
        # 체크포인트 파일도 포함
        checkpoint = os.path.join(self.results_dir, "checkpoint_latest.json")
        if os.path.exists(checkpoint):
            files.append(checkpoint)
        if not files:
            return

        loaded_hof = 0
        loaded_map = 0
        loaded_sub = 0
        all_exprs = set()

        # 모든 이전 결과 파일을 합산 (최신 우선)
        for filepath in reversed(files):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                continue

            # 명예의 전당 복원
            for entry in data.get("hall_of_fame", []):
                expr = entry.get("expression", "")
                metrics = entry.get("metrics")
                settings = entry.get("settings", {})
                if not expr or not metrics or expr in all_exprs:
                    continue

                dummy_tree = Node("field", expr[:20])
                ind = Individual(dummy_tree, settings)
                ind.expression = expr
                ind.metrics = metrics
                ind.iqc_score = float(entry.get("iqc_score", 0))
                ind.simulated = True
                ind.submitted = entry.get("submitted", False)
                ind.round_num = entry.get("round", 0)
                ind.birth_operator = entry.get("birth_operator", "loaded")

                self.hall_of_fame.append(ind)
                all_exprs.add(expr)
                loaded_hof += 1

                # 파레토 아카이브에도 추가 (상위 개체)
                if ind.iqc_score > 2.0:
                    self._add_pareto_archive(ind)

            # MAP-Elites 복원
            for key_str, cell in data.get("map_elites", {}).get("cells", {}).items():
                expr = cell.get("expression", "")
                metrics = cell.get("metrics")
                settings = cell.get("settings", {})
                if not expr or expr in all_exprs:
                    continue

                dummy_tree = Node("field", expr[:20])
                ind = Individual(dummy_tree, settings or {})
                ind.expression = expr
                ind.metrics = metrics
                ind.iqc_score = float(cell.get("iqc_score", 0))
                ind.simulated = True

                if metrics:
                    self.map_elites.try_add(ind)
                    loaded_map += 1
                all_exprs.add(expr)

            # 제출 기록 복원
            submitted_exprs = {s.expression for s in self.submitted_alphas}
            for entry in data.get("submitted_alphas", []):
                expr = entry.get("expression", "")
                if expr and expr not in submitted_exprs:
                    dummy_tree = Node("field", expr[:20])
                    ind = Individual(dummy_tree, entry.get("settings", {}))
                    ind.expression = expr
                    ind.metrics = entry.get("metrics")
                    ind.alpha_id = entry.get("alpha_id")
                    ind.iqc_score = float(entry.get("iqc_score", 0))
                    ind.simulated = True
                    ind.submitted = True
                    self.submitted_alphas.append(ind)
                    submitted_exprs.add(expr)
                    loaded_sub += 1

            # AOS 통계 복원 (최신 파일에서만)
            if filepath == files[-1]:
                op_stats = data.get("operator_stats", {})
                for op, avg_reward in op_stats.items():
                    if op in self.aos.counts and avg_reward != 0:
                        # 가상 기록 주입 (10회분)
                        for _ in range(10):
                            self.aos.update(op, avg_reward)

                # 라운드 이어서 하기 정보 복원
                last_rnd = data.get("last_round")
                if last_rnd is not None and isinstance(last_rnd, int) and last_rnd < 7:
                    self.resume_round = last_rnd + 1  # 다음 라운드부터
                    self.resume_region = data.get("last_region")
                    print(f"  🔄 라운드 {self.resume_round}부터 이어서 시작 가능")

        # 명예의 전당 정렬 + 상위 100개만 유지
        if self.hall_of_fame:
            self.hall_of_fame.sort(key=lambda x: x.iqc_score, reverse=True)
            self.hall_of_fame = self.hall_of_fame[:100]

        # seen_exprs 업데이트
        self.seen_exprs.update(all_exprs)

        total = loaded_hof + loaded_map + loaded_sub
        if total > 0:
            print(f"  📂 이전 결과 로딩 ({len(files)}개 파일)")
            print(f"     명예의전당 {loaded_hof}개 | MAP-Elites {loaded_map}개 | "
                  f"파레토 {len(self.pareto_archive)}개 | 제출기록 {loaded_sub}개")

    def reset_for_next_cycle(self):
        self.seen_exprs.clear()
        self.round_history.clear()
        self._temperature = 1.0
        print(f"  🔄 사이클 리셋 (명예의전당 {len(self.hall_of_fame)}개 "
              f"MAP-Elites {self.map_elites.size}개 유지)")

    @property
    def total_submitted_count(self) -> int:
        return len(self.submitted_alphas)

    # ─── SA 유틸 ───────────────────────────────────────────

    def _sa_accept(self, old_score: float, new_score: float) -> bool:
        old_score = float(old_score or 0)
        new_score = float(new_score or 0)
        if new_score >= old_score:
            return True
        if self._temperature < 0.01:
            return False
        delta = (new_score - old_score) / max(self._temperature, 0.01)
        return random.random() < math.exp(delta)

    def _cool_temperature(self, gen: int, total_gen: int):
        self._temperature = max(0.01, 1.0 * (0.85 ** gen))

    # ─── 메인 실행 ─────────────────────────────────────────

    def run_all_rounds(
        self,
        search_space: dict | None = None,
        auto_submit: bool = False,
        rounds: list[int] | None = None,
    ) -> list[Individual]:
        space = search_space or SEARCH_SPACES[0]
        round_nums = rounds or list(range(1, 8))
        region_tag = f"{space['region']}/{space['universe']}/d{space.get('delay', 1)}"

        # 라운드 이어서 하기: 같은 리전이면 완료된 라운드 스킵
        if self.resume_round is not None:
            if (self.resume_region == region_tag
                    or self.resume_region is None
                    or self.resume_region == ""):
                original = list(round_nums)
                round_nums = [r for r in round_nums if r >= self.resume_round]
                if len(round_nums) < len(original):
                    skipped = [r for r in original if r < self.resume_round]
                    print(f"\n  ⏩ 라운드 {skipped} 스킵 (이전 체크포인트에서 완료)")
                self.resume_round = None  # 한 번만 적용
                self.resume_region = None

        print(f"\n{'='*65}")
        print(f"🏆 IQC 7라운드 알파 진화 v4 (Island+Lexicase+DE+SHADE+MAP+Surrogate)")
        print(f"   리전: {space['region']} / {space['universe']} / delay={space.get('delay', 1)}")
        print(f"   라운드: {round_nums}")
        print(f"   섬: {self.NUM_ISLANDS}개 | 이주: {self.MIGRATION_INTERVAL}세대마다")
        surr_status = "ready" if self.surrogate.is_ready else f"학습중({len(self.surrogate.training_data)}샘플)"
        print(f"   Surrogate: {surr_status} | 패턴학습: {self.pattern_learner.total_analyzed}개")
        print(f"{'='*65}")

        for rnd in round_nums:
            if rnd not in ROUND_CONFIGS:
                print(f"\n⚠️  라운드 {rnd} 설정 없음, 건너뜀")
                continue

            config = ROUND_CONFIGS[rnd]
            print(f"\n\n{'━'*65}")
            print(f"🔄 라운드 {rnd}/7: {config['name']}")
            print(f"   개체수={config['population_size']} 세대수={config['generations']}")
            print(f"   MAP커버리지={self.map_elites.coverage():.1%}")
            print(f"{'━'*65}")

            if rnd == 5:
                self._run_multi_region_round(rnd, config, auto_submit)
            else:
                try:
                    self._run_single_round(rnd, config, space, auto_submit)
                except RegionUnavailableError as e:
                    print(f"\n  ⛔ {e}")
                    print(f"     → 리전 {region_tag} 전체 스킵")
                    return [ind for ind in self.hall_of_fame if ind.is_submittable()]

            # 라운드 끝날 때마다 패턴 학습 업데이트
            if self.hall_of_fame:
                new_data = [
                    {"expression": ind.expression, "iqc_score": ind.iqc_score}
                    for ind in self.hall_of_fame
                    if ind.round_num == rnd
                ]
                if new_data:
                    self.pattern_learner.analyze(new_data)

            # 라운드 끝날 때마다 중간 저장 (크래시 대비)
            self._save_checkpoint(rnd, region=region_tag)

        # 필드 탐색 (전체 라운드 후)
        self._explore_new_fields(space, auto_submit)

        self._save_final()
        self._print_final_summary()
        return [ind for ind in self.hall_of_fame if ind.is_submittable()]

    # ─── 단일 라운드 (Island Model) ───────────────────────

    def _run_single_round(self, rnd, config, space, auto_submit):
        # 라운드 시작 시 structural dedup 캐시 리셋 (HoF 구조는 유지)
        hof_structures = set()
        for ind in self.hall_of_fame + self.submitted_alphas:
            hof_structures.add(ind.tree.structural_hash())
        self._seen_structures = hof_structures

        # 리전 태그 (체크포인트 저장용)
        region_tag = f"{space['region']}/{space['universe']}/d{space.get('delay', 1)}"
        # 섬 생성
        islands = self._create_islands(rnd, config, space)

        for gen in range(config["generations"]):
            self._cool_temperature(gen, config["generations"])

            print(f"\n  ── 세대 {gen+1}/{config['generations']} "
                  f"(T={self._temperature:.2f}) ──")

            # 각 섬 독립 진화
            for island in islands:
                # Early stopping: 정체 섬은 평가 스킵 → 카타클리즘으로 직행
                if island.should_skip_eval() and gen > 1:
                    print(f"    ⏩ 섬{island.island_id} 정체 스킵 (best={island.best_score:.2f})")
                    island.stagnation = 3  # 카타클리즘 트리거
                    continue

                self._evaluate_population(island.population, space)
                print(f"    📊 섬{island.island_id} 결과 처리중...", end="", flush=True)
                self._post_generation_update(island)  # SHADE/AOS 업데이트
                island.update_best()

                # NSGA-II 정렬
                evaluated = [ind for ind in island.population
                             if ind.simulated and ind.metrics]
                if evaluated:
                    fronts = _fast_non_dominated_sort(evaluated)
                    for front in fronts:
                        _crowding_distance(front)
                print(f" ✓", flush=True)

            # 전체 통계
            all_evaluated = []
            for island in islands:
                all_evaluated.extend(
                    ind for ind in island.population
                    if ind.simulated and ind.metrics
                )

            if all_evaluated:
                best = max(all_evaluated, key=lambda x: x.iqc_score)
                island_scores = [f"I{isl.island_id}:{isl.best_score:.2f}"
                                 for isl in islands]
                print(f"  🏆 최고: Score={best.iqc_score:.2f} | "
                      f"{self.evaluator.format_metrics(best.metrics)}")
                print(f"     섬별: {' '.join(island_scores)}")

                # 명예의 전당 + MAP-Elites + 파레토 + 근접 탈락
                for ind in all_evaluated:
                    if ind.iqc_score > 1.5:
                        self._add_hall_of_fame(ind)
                    elif ind.iqc_score > 0.5:
                        self._add_near_miss(ind)
                    self.map_elites.try_add(ind)
                    if ind.pareto_rank == 0:
                        self._add_pareto_archive(ind)

                # 제출
                submittable = [ind for ind in all_evaluated if ind.is_submittable()]
                if submittable:
                    print(f"  ✅ 제출 가능: {len(submittable)}개")
                    if auto_submit:
                        for ind in submittable:
                            self._try_submit(ind)

                    if config.get("param_search"):
                        top3 = sorted(submittable,
                                       key=lambda x: x.iqc_score, reverse=True)[:3]
                        for ind in top3:
                            self._optimize_params(ind, space)

                # 조기 파라미터 스캔: R1~R3에서도 유망 알파 발견 시 빠른 튜닝
                # (param_search=False 라운드에서도 score > 2.0이면 시도)
                if not config.get("param_search") and gen == config["generations"] - 1:
                    near_submittable = [
                        ind for ind in all_evaluated
                        if not ind.is_submittable() and ind.iqc_score > 2.0
                    ]
                    if near_submittable:
                        top_near = sorted(near_submittable,
                                          key=lambda x: x.iqc_score, reverse=True)[:2]
                        print(f"  🔧 조기 파라미터 스캔: {len(top_near)}개 유망 알파")
                        for ind in top_near:
                            self._optimize_params(ind, space)

            # AOS 통계 출력 (5세대마다) + 체크포인트 (3세대마다 또는 마지막)
            if (gen + 1) % 5 == 0:
                stats = self.aos.get_stats()
                top_ops = sorted(stats.items(), key=lambda x: -x[1])[:4]
                ops_str = " ".join(f"{op}={r:.2f}" for op, r in top_ops)
                print(f"     🎯 AOS: {ops_str}")
            if (gen + 1) % 3 == 0 or gen == config["generations"] - 1:
                print(f"  💾 체크포인트 저장 (라운드 {rnd})", flush=True)
                self._save_checkpoint(rnd, region=region_tag)

            # 이주 (ring topology)
            if (gen + 1) % self.MIGRATION_INTERVAL == 0 and len(islands) > 1:
                self._migrate(islands)

            # 정체 감지 → 카타클리즘
            for island in islands:
                if island.stagnation >= 3:
                    print(f"  💥 섬{island.island_id} 정체! 카타클리즘")
                    self._cataclysm(island.population, config, space)
                    island.stagnation = 0
                    self._temperature = min(1.0, self._temperature * 2.0)

            # 다음 세대
            if gen < config["generations"] - 1:
                print(f"    🧬 다음 세대 생성중...", end="", flush=True)
                for island in islands:
                    island.population = self._next_generation(
                        island, config, space, rnd,
                    )
                    for ind in island.population:
                        ind.age += 1
                print(f" ✓", flush=True)

        self.round_history.append({
            "round": rnd, "name": config["name"],
            "hall_of_fame_count": len(self.hall_of_fame),
            "submitted_count": len(self.submitted_alphas),
            "best_score": max((ind.iqc_score for ind in self.hall_of_fame), default=0),
            "pareto_archive_size": len(self.pareto_archive),
            "map_elites_coverage": self.map_elites.coverage(),
        })
    def _explore_new_fields(self, space: dict, auto_submit: bool):
        """
        미사용 데이터필드 자동 탐색 (v2 — 배치 시뮬).
        """
        if not self.field_explorer._loaded:
            return

        unused = self.field_explorer.discover_unused()
        if not unused:
            return

        sample_fields = self.field_explorer.sample_untested(n=15)
        if not sample_fields:
            return

        print(f"\n  🔍 필드 탐색: {len(sample_fields)}개 미사용 필드 테스트")

        # 모든 필드의 테스트 수식을 한 번에 배치로 구성
        batch_items = []
        batch_meta = []  # (field, expr)
        for field in sample_fields:
            test_exprs = self.field_explorer.generate_test_expressions(field)
            for expr in test_exprs[:3]:
                settings = self._build_settings(space, is_multiline=False)
                batch_items.append((expr, settings))
                batch_meta.append((field, expr, settings))

        if not batch_items:
            return

        print(f"    📡 {len(batch_items)}개 수식 배치 시뮬...")
        try:
            results = self.api.simulate_batch(
                batch_items, concurrent=5, multi=5,
                config={"check_submission": True, "check_self_corr": True},
            )
        except Exception as e:
            print(f"    ❌ 필드 탐색 배치 에러: {str(e)[:80]}")
            return

        # 결과 처리 — 필드별 최고 Sharpe 추적
        field_best: dict[str, float] = {}
        for i, r in enumerate(results):
            if i >= len(batch_meta):
                break
            field, expr, settings = batch_meta[i]
            metrics = self.api.parse_batch_result(r)
            if metrics is None:
                continue

            sharpe = float(metrics.get("sharpe") or 0)
            self.surrogate.add_sample(expr, metrics)

            prev_best = field_best.get(field, -999)
            field_best[field] = max(prev_best, sharpe)

            if sharpe > 0.5:
                from alpha_ast import Node
                tree = Node("field", field)
                ind = Individual(tree, settings)
                ind.metrics = metrics
                ind.alpha_id = metrics.get("alpha_id")
                ind.simulated = True
                ind.evaluate()
                if ind.iqc_score > 1.0:
                    self._add_hall_of_fame(ind)
                    print(f"    ✨ 유망 필드: {field} (Sharpe={sharpe:.3f})")
                if ind.is_submittable() and auto_submit:
                    self._try_submit(ind)

        for field, best_sharpe in field_best.items():
            self.field_explorer.record_result(field, best_sharpe)

        promising = self.field_explorer.get_promising(10)
        if promising:
            print(f"    📊 유망 필드 {len(promising)}개 발견: {', '.join(promising[:5])}")



    # ─── Island 이주 (Ring Topology) ──────────────────────

    def _migrate(self, islands: list[Island]):
        """
        Ring topology 이주: 각 섬의 최고 개체를 다음 섬으로 이주.
        v2: 트리 해시 기반 빠른 다양성 측정 (structural_distance 대체).
        """
        n = len(islands)
        migrants = []

        for i in range(n):
            src = islands[i]
            dst = islands[(i + 1) % n]

            evaluated = [ind for ind in src.population
                         if ind.simulated and ind.metrics]
            if not evaluated:
                migrants.append((i, []))
                continue

            evaluated.sort(key=lambda x: x.iqc_score, reverse=True)
            selected = []

            # 최고 1개
            selected.append(evaluated[0])

            # 나머지: 받는 섬과 필드 겹침이 가장 적은 개체 (해시 기반 O(n))
            dst_fields = set()
            for ind in dst.population[:10]:
                dst_fields |= ind.tree.all_fields()

            candidates = []
            for cand in evaluated[1:]:
                if cand in selected:
                    continue
                cand_fields = cand.tree.all_fields()
                if not cand_fields:
                    overlap = 1.0
                else:
                    overlap = len(cand_fields & dst_fields) / len(cand_fields)
                candidates.append((cand, overlap))

            # 겹침 적은 순으로 선택
            candidates.sort(key=lambda x: x[1])
            for cand, _ in candidates[:self.MIGRATION_SIZE - 1]:
                selected.append(cand)

            migrants.append((i, selected))

        # 이주 실행
        for i in range(n):
            dst_idx = (i + 1) % n
            _, migs = migrants[i]
            if not migs:
                continue

            dst = islands[dst_idx]
            dst.population.sort(key=lambda x: x.iqc_score)
            for j, mig in enumerate(migs):
                if j < len(dst.population):
                    new_ind = Individual(
                        copy.deepcopy(mig.tree), mig.settings.copy(),
                    )
                    new_ind.metrics = mig.metrics
                    new_ind.iqc_score = mig.iqc_score
                    new_ind.simulated = True
                    new_ind.island_id = dst_idx
                    new_ind.round_num = mig.round_num
                    dst.population[j] = new_ind

        total_mig = sum(len(m) for _, m in migrants)
        print(f"     🔀 이주: {total_mig}개체 (ring topology)")

    # ─── 섬 생성 ──────────────────────────────────────────

    def _create_islands(self, rnd, config, space) -> list[Island]:
        total_pop = config["population_size"]
        island_size = total_pop // self.NUM_ISLANDS
        islands = []

        for isl_id in range(self.NUM_ISLANDS):
            # 각 섬마다 다른 전략 비중
            island_config = config.copy()
            if isl_id == 0:
                # 탐색 섬: 랜덤 비중 높음
                island_config["strategy_mix"] = {
                    "random": 0.7, "template": 0.2, "evolved": 0.1,
                }
            elif isl_id == 1:
                # 활용 섬: 엘리트 비중 높음
                island_config["strategy_mix"] = {
                    "evolved": 0.7, "template": 0.2, "random": 0.1,
                }
            elif isl_id == 2:
                # MAP-Elites + 멀티라인 섬: 아카이브에서 시드 + 멀티라인 전략
                island_config["strategy_mix"] = {
                    "map_elites": 0.3, "template": 0.3, "random": 0.2, "evolved": 0.2,
                }
            else:
                # 균형 섬
                island_config["strategy_mix"] = config["strategy_mix"]

            island_config["population_size"] = island_size
            pop = self._create_population(rnd, island_config, space, isl_id)

            shade = SHADEMemory(H=10)
            aos = AdaptiveOperatorSelector(self.GENETIC_OPS, window=50)
            island = Island(isl_id, pop, shade, aos)
            islands.append(island)

        return islands

    # ─── Round 5: 멀티 리전 ───────────────────────────────

    def _run_multi_region_round(self, rnd, config, auto_submit):
        """
        멀티 리전 확장 라운드 (v3 — 배치 시뮬 + 상위 리전 집중).
        1) priority 1~2 리전만 Phase 1+2 실행 (최대 6개)
        2) 나머지 리전은 Phase 1 배치 테스트만 (미니 진화 스킵)
        3) 리전 간 교차 수분 (cross-pollination)
        """
        if not self.hall_of_fame:
            print("  ⚠️  명예의 전당 비어있음, 기본 탐색")
            self._run_single_round(rnd, config, SEARCH_SPACES[0], auto_submit)
            return

        top_exprs = sorted(self.hall_of_fame,
                           key=lambda x: x.iqc_score, reverse=True)[:20]

        region_results: dict[str, list] = {}

        # 리전을 priority 기준으로 분류
        primary_spaces = [s for s in SEARCH_SPACES if s.get("priority", 3) <= 2]
        secondary_spaces = [s for s in SEARCH_SPACES if s.get("priority", 3) > 2]

        # Phase 1+2: 주요 리전 (priority 1~2) — 배치 테스트 + 미니 진화
        for space in primary_spaces:
            region = space["region"]
            universe = space["universe"]
            delay = space.get("delay", 1)
            print(f"\n  🌐 {region}/{universe} (delay={delay}) [주요]")

            region_key = f"{region}_{universe}_d{delay}"
            region_results[region_key] = []

            # Phase 1: 기존 top 알파 배치 테스트
            batch_items = []
            batch_meta = []
            for ind in top_exprs:
                is_ml = ind.is_multiline
                settings = self._build_settings(space, is_multiline=is_ml)
                settings["decay"] = ind.settings.get("decay", 0)
                settings["truncation"] = ind.settings.get("truncation", 0.08)
                batch_items.append((ind.expression, settings))
                batch_meta.append((ind, settings))

            if batch_items:
                print(f"    📡 Top {len(batch_items)}개 알파 배치 테스트...")
                try:
                    results = self.api.simulate_batch(
                        batch_items, concurrent=5, multi=5,
                        config={"check_submission": True, "check_self_corr": True},
                    )
                except Exception as e:
                    print(f"    ❌ 배치 에러: {str(e)[:80]}")
                    results = []

                for i, r in enumerate(results):
                    if i >= len(batch_meta):
                        break
                    orig_ind, settings = batch_meta[i]
                    metrics = self.api.parse_batch_result(r)
                    if metrics is None:
                        continue

                    new_ind = Individual(copy.deepcopy(orig_ind.tree), settings)
                    new_ind.metrics = metrics
                    new_ind.alpha_id = metrics.get("alpha_id")
                    new_ind.simulated = True
                    new_ind.round_num = rnd
                    new_ind.evaluate()

                    self.surrogate.add_sample(orig_ind.expression, metrics)
                    region_results[region_key].append(new_ind)

                    if new_ind.is_submittable():
                        print(f"    ✅ {self.evaluator.format_metrics(metrics)}")
                        self._add_hall_of_fame(new_ind)
                        self.map_elites.try_add(new_ind)
                        if auto_submit:
                            self._try_submit(new_ind)

            # Phase 2: 리전별 미니 진화 라운드
            mini = {**config, "population_size": 40, "generations": 3}
            self._run_single_round(rnd, mini, space, auto_submit)

        # Phase 1 only: 보조 리전 (priority 3) — 배치 테스트만, 미니 진화 스킵
        if secondary_spaces:
            print(f"\n  🌐 보조 리전 {len(secondary_spaces)}개 배치 스캔...")
            for space in secondary_spaces:
                region = space["region"]
                universe = space["universe"]
                delay = space.get("delay", 1)
                region_key = f"{region}_{universe}_d{delay}"
                region_results[region_key] = []

                batch_items = []
                batch_meta = []
                # 보조 리전은 top 10만 테스트 (20 → 10)
                for ind in top_exprs[:10]:
                    is_ml = ind.is_multiline
                    settings = self._build_settings(space, is_multiline=is_ml)
                    settings["decay"] = ind.settings.get("decay", 0)
                    settings["truncation"] = ind.settings.get("truncation", 0.08)
                    batch_items.append((ind.expression, settings))
                    batch_meta.append((ind, settings))

                if batch_items:
                    print(f"    📡 {region}/{universe} d{delay}: Top {len(batch_items)}개 스캔...")
                    try:
                        results = self.api.simulate_batch(
                            batch_items, concurrent=5, multi=5,
                            config={"check_submission": True, "check_self_corr": True},
                        )
                    except Exception as e:
                        print(f"    ❌ 배치 에러: {str(e)[:80]}")
                        results = []

                    for i, r in enumerate(results):
                        if i >= len(batch_meta):
                            break
                        orig_ind, settings = batch_meta[i]
                        metrics = self.api.parse_batch_result(r)
                        if metrics is None:
                            continue

                        new_ind = Individual(copy.deepcopy(orig_ind.tree), settings)
                        new_ind.metrics = metrics
                        new_ind.alpha_id = metrics.get("alpha_id")
                        new_ind.simulated = True
                        new_ind.round_num = rnd
                        new_ind.evaluate()

                        self.surrogate.add_sample(orig_ind.expression, metrics)
                        region_results[region_key].append(new_ind)

                        if new_ind.is_submittable():
                            print(f"    ✅ {self.evaluator.format_metrics(metrics)}")
                            self._add_hall_of_fame(new_ind)
                            self.map_elites.try_add(new_ind)
                            if auto_submit:
                                self._try_submit(new_ind)

        # Phase 3: 리전 간 교차 수분 — 배치로 처리
        cross_candidates = []
        for key, results in region_results.items():
            good = [r for r in results if r.iqc_score > 2.0]
            cross_candidates.extend(good)

        if len(cross_candidates) >= 2:
            print(f"\n  🔀 리전 간 교차 수분: {len(cross_candidates)}개 후보")
            cross_batch = []
            cross_meta = []
            for _ in range(min(10, len(cross_candidates))):
                p1, p2 = random.sample(cross_candidates, 2)
                try:
                    child_tree = crossover(p1.tree, p2.tree)
                    settings = p1.settings.copy()
                    child = Individual(child_tree, settings)
                    if child.expression not in self.seen_exprs:
                        self.seen_exprs.add(child.expression)
                        cross_batch.append((child.expression, settings))
                        cross_meta.append(child)
                except Exception:
                    continue

            if cross_batch:
                try:
                    results = self.api.simulate_batch(
                        cross_batch, concurrent=5, multi=5,
                        config={"check_submission": True, "check_self_corr": True},
                    )
                    for i, r in enumerate(results):
                        if i >= len(cross_meta):
                            break
                        child = cross_meta[i]
                        metrics = self.api.parse_batch_result(r)
                        if metrics is None:
                            continue
                        child.metrics = metrics
                        child.simulated = True
                        child.round_num = rnd
                        child.evaluate()
                        if child.is_submittable():
                            self._add_hall_of_fame(child)
                            if auto_submit:
                                self._try_submit(child)
                            print(f"    🔀 교차 수분 성공! Score={child.iqc_score:.2f}")
                except Exception:
                    pass

    # ─── 개체군 생성 ───────────────────────────────────────

    def _create_population(self, rnd, config, space, island_id=0):
        pop_size = config["population_size"]
        mix = config["strategy_mix"]
        max_depth = config.get("max_depth", 4)
        population = []

        # 멀티라인 비율: 라운드 3+ 에서 20%, 그 외 10%
        multiline_ratio = 0.2 if rnd >= 3 else 0.1

        # delay=0이면 delay0 전략 사용
        delay = space.get("delay", 1)
        region = space.get("region", "USA")
        region_cfg = REGION_CONFIGS.get(region, {})
        use_asia = region_cfg.get("preferred_fields") == "asia"

        # 파레토 아카이브에서 이월
        if rnd > 1 and self.pareto_archive:
            archive_count = min(int(pop_size * 0.08), len(self.pareto_archive))
            for ind in self.pareto_archive[:archive_count]:
                settings = self._build_settings(space, is_multiline=ind.is_multiline)
                new = Individual(copy.deepcopy(ind.tree), settings)
                new.round_num = rnd
                new.island_id = island_id
                population.append(new)

        # MAP-Elites 아카이브에서 시드
        map_ratio = mix.get("map_elites", 0)
        if map_ratio > 0 and self.map_elites.size > 0:
            map_count = int(pop_size * map_ratio)
            map_seeds = self.map_elites.sample(map_count)
            for ind in map_seeds:
                settings = self._build_settings(space, is_multiline=ind.is_multiline)
                new = Individual(copy.deepcopy(ind.tree), settings)
                new.round_num = rnd
                new.island_id = island_id
                if new.expression not in {p.expression for p in population}:
                    population.append(new)

        # 이전 라운드 엘리트 이월
        if rnd > 1 and self.hall_of_fame:
            evolved_count = int(pop_size * mix.get("evolved", 0))
            top = sorted(self.hall_of_fame,
                         key=lambda x: x.iqc_score, reverse=True)
            for ind in top[:evolved_count]:
                if ind.expression not in {p.expression for p in population}:
                    settings = self._build_settings(space, is_multiline=ind.is_multiline)
                    new = Individual(copy.deepcopy(ind.tree), settings)
                    new.round_num = rnd
                    new.island_id = island_id
                    population.append(new)

        # 전략 템플릿
        template_count = int(pop_size * mix.get("template", 0))
        for _ in range(template_count):
            if delay == 0 and random.random() < 0.4:
                strategy = random.choice(StrategySeeds.delay0_strategies())
            elif use_asia and random.random() < 0.3:
                strategy = random.choice(StrategySeeds.asia_strategies())
            else:
                strategy = random.choice(self.strategies)
            tree = strategy()
            is_ml = tree.is_multiline
            settings = self._build_settings(space, is_multiline=is_ml)
            ind = Individual(tree, settings)
            ind.round_num = rnd
            ind.island_id = island_id
            population.append(ind)

        # 패턴 학습 기반 시드 (전체의 15%)
        if self.pattern_learner.total_analyzed >= 5:
            learned_count = int(pop_size * 0.15)
            learned_added = 0
            for _ in range(learned_count * 2):
                if learned_added >= learned_count:
                    break
                if len(population) >= pop_size:
                    break
                tree = self.pattern_learner.generate_learned_tree(max_depth=max_depth)
                settings = self._build_settings(space, is_multiline=tree.is_multiline)
                ind = Individual(tree, settings)
                ind.round_num = rnd
                ind.island_id = island_id
                ind.birth_operator = "pattern_learned"
                if ind.expression not in self.seen_exprs:
                    population.append(ind)
                    self.seen_exprs.add(ind.expression)
                    learned_added += 1
            if learned_added > 0:
                print(f"    🧠 패턴 학습 시드: {learned_added}개 생성")

        # 멀티라인 개체 생성
        multiline_count = int(pop_size * multiline_ratio)
        for _ in range(multiline_count):
            if len(population) >= pop_size:
                break
            tree = rand_multiline(max_depth=min(max_depth + 1, 6))
            settings = self._build_settings(space, is_multiline=True)
            ind = Individual(tree, settings)
            ind.round_num = rnd
            ind.island_id = island_id
            if ind.expression not in self.seen_exprs:
                population.append(ind)
                self.seen_exprs.add(ind.expression)

        # 랜덤
        safety = 0
        while len(population) < pop_size and safety < pop_size * 3:
            safety += 1
            depth = random.choice([2, 3, max_depth, max_depth + 1])
            tree = rand_tree(max_depth=min(depth, 6))
            settings = self._build_settings(space, is_multiline=False)
            ind = Individual(tree, settings)
            ind.round_num = rnd
            ind.island_id = island_id
            if ind.expression not in self.seen_exprs:
                population.append(ind)
                self.seen_exprs.add(ind.expression)

        # 그래도 부족하면 중복 허용
        while len(population) < pop_size:
            tree = rand_tree(max_depth=min(max_depth, 6))
            settings = self._build_settings(space, is_multiline=False)
            ind = Individual(tree, settings)
            ind.round_num = rnd
            ind.island_id = island_id
            population.append(ind)

        return population[:pop_size]

    def _build_settings(self, space, is_multiline=False):
        region = space["region"]
        delay = space.get("delay", 1)
        region_cfg = REGION_CONFIGS.get(region, {})
        neut = region_cfg.get("preferred_neutralization", "SUBINDUSTRY")

        # 20% 확률로 다른 neutralization 시도 (CONCENTRATED_WEIGHT 회피)
        if random.random() < 0.2:
            neut = random.choice(["SUBINDUSTRY", "INDUSTRY", "SECTOR"])

        # decay 기본값: 0 대신 4~6 (turnover 안정화)
        default_decay = random.choice([4, 6])

        settings = {
            "region": region,
            "universe": space["universe"],
            "delay": delay,
            "decay": default_decay,
            "neutralization": neut,
            "truncation": 0.08,
        }

        # delay=0 오버라이드
        if delay == 0:
            settings["decay"] = random.choice(DELAY0_OVERRIDES["preferred_decay"])
            settings["truncation"] = random.choice(
                DELAY0_OVERRIDES["preferred_truncation"])
            settings["neutralization"] = random.choice(
                DELAY0_OVERRIDES["preferred_neutralization"])

        # 멀티라인이면 language를 REGULAR로
        if is_multiline:
            settings["language"] = "REGULAR"

        return settings


    # ─── 평가 ──────────────────────────────────────────────

    def _evaluate_population(self, pop, space):
        unevaluated = [ind for ind in pop if not ind.simulated]
        total = len(unevaluated)

        # ── Self-Correlation 사전 필터: 필드 시그니처 기반 (캐시) ──
        if unevaluated and (self.hall_of_fame or self.submitted_alphas):
            cur_version = len(self.hall_of_fame) + len(self.submitted_alphas)
            if cur_version != self._known_sigs_version:
                self._known_field_sigs = set()
                for ref in (self.hall_of_fame + self.submitted_alphas):
                    sig = frozenset(ref.tree.all_fields())
                    if sig:
                        self._known_field_sigs.add(sig)
                self._known_sigs_version = cur_version
            known_sigs = self._known_field_sigs
            if known_sigs:
                sc_skipped = 0
                surviving = []
                for ind in unevaluated:
                    ind_fields = ind.tree.all_fields()
                    if not ind_fields:
                        surviving.append(ind)
                        continue
                    # 기존 알파와 필드 겹침 비율 체크
                    too_similar = False
                    for ks in known_sigs:
                        overlap = len(ind_fields & ks)
                        union = len(ind_fields | ks)
                        if union > 0 and overlap / union > 0.85:
                            # 필드가 거의 같으면 구조도 체크
                            too_similar = True
                            break
                    if too_similar:
                        ind.simulated = True
                        ind.iqc_score = 0.0
                        sc_skipped += 1
                    else:
                        surviving.append(ind)
                if sc_skipped > 0:
                    print(f"    🔄 Self-Corr 사전필터: {sc_skipped}개 스킵 (필드 유사)")
                unevaluated = surviving
                total = len(unevaluated)

        # ── Structural Dedup: 필드+연산자 구조 동일하면 첫 번째만 평가 ──
        if unevaluated:
            struct_skipped = 0
            struct_surviving = []
            for ind in unevaluated:
                sh = ind.tree.structural_hash()
                if sh in self._seen_structures:
                    ind.simulated = True
                    ind.iqc_score = 0.0
                    struct_skipped += 1
                else:
                    self._seen_structures.add(sh)
                    struct_surviving.append(ind)
            if struct_skipped > 0:
                print(f"    🔗 구조 중복 필터: {struct_skipped}개 스킵 (window/상수만 다른 변형)")
            unevaluated = struct_surviving
            total = len(unevaluated)

        # Surrogate 사전 필터링 (모델 준비 시)
        if self.surrogate.is_ready and total > 10:
            exprs = [ind.expression for ind in unevaluated]
            keep_idx = set(self.surrogate.filter_candidates(exprs, top_ratio=0.6))
            skipped = 0
            for i, ind in enumerate(unevaluated):
                if i not in keep_idx:
                    ind.simulated = True  # 스킵 처리
                    ind.iqc_score = 0.0
                    skipped += 1
            unevaluated = [ind for ind in unevaluated if not ind.simulated]
            if skipped > 0:
                print(f"    🤖 Surrogate 필터: {skipped}개 스킵, {len(unevaluated)}개 평가")
            total = len(unevaluated)

        if not unevaluated:
            return

        # ── 최종 수식 유효성 검증 (API 전송 전) ──
        pre_valid = []
        expr_invalid = 0
        for ind in unevaluated:
            expr = ind.expression
            # 기본 검증: 비어있거나 너무 짧은 수식
            if not expr or len(expr.strip()) < 3:
                ind.simulated = True
                ind.iqc_score = 0.0
                expr_invalid += 1
                continue
            # 괄호 밸런스
            if expr.count("(") != expr.count(")"):
                ind.simulated = True
                ind.iqc_score = 0.0
                expr_invalid += 1
                continue
            # 빈 함수 호출 func()
            if "()" in expr:
                ind.simulated = True
                ind.iqc_score = 0.0
                expr_invalid += 1
                continue
            # 멀티라인: 마지막 줄이 세미콜론이면 안됨, 할당줄은 세미콜론 필수
            if "\n" in expr:
                lines = expr.split("\n")
                bad = False
                for line in lines[:-1]:
                    if not line.strip().endswith(";"):
                        bad = True
                        break
                if lines[-1].strip().endswith(";"):
                    bad = True
                if not lines[-1].strip():
                    bad = True
                if bad:
                    ind.simulated = True
                    ind.iqc_score = 0.0
                    expr_invalid += 1
                    continue
            # trailing/leading 연산자
            stripped = expr.rstrip(";").strip()
            if stripped and stripped[-1] in ("+", "-", "*", "/", "?", ":"):
                ind.simulated = True
                ind.iqc_score = 0.0
                expr_invalid += 1
                continue
            # leading 연산자 (수식이 /, *, +, ? 등으로 시작)
            first_char = stripped[0] if stripped else ""
            if first_char in ("*", "/", "?", ":", "+"):
                ind.simulated = True
                ind.iqc_score = 0.0
                expr_invalid += 1
                continue
            # 멀티라인일 때 각 줄의 = 오른쪽이 연산자로 시작하는지도 체크
            if "\n" in expr:
                line_bad = False
                for line in expr.split("\n"):
                    s = line.strip().rstrip(";")
                    if "=" in s:
                        rhs = s.split("=", 1)[1].strip()
                        if rhs and rhs[0] in ("*", "/", "?", ":", "+"):
                            line_bad = True
                            break
                    elif s and s[0] in ("*", "/", "?", ":", "+"):
                        line_bad = True
                        break
                if line_bad:
                    ind.simulated = True
                    ind.iqc_score = 0.0
                    expr_invalid += 1
                    continue
            # 필드가 하나도 없는 수식 (상수/스칼라만) → dimensions "None" 에러 방지
            if not ind.tree.all_fields():
                ind.simulated = True
                ind.iqc_score = 0.0
                expr_invalid += 1
                continue
            pre_valid.append(ind)
        if expr_invalid > 0:
            print(f"    🚫 수식 검증 실패: {expr_invalid}개 제외 (불완전/잘못된 수식)")
        unevaluated = pre_valid
        total = len(unevaluated)
        if not unevaluated:
            return

        # 배치 시뮬레이션 (동시 5개 × 멀티 5개)
        batch_items = []
        for ind in unevaluated:
            batch_items.append((ind.expression, ind.settings))

        BATCH_SIZE = 40  # 한 번에 보내는 묶음 크기
        result_idx = 0

        for batch_start in range(0, len(batch_items), BATCH_SIZE):
            batch_slice = batch_items[batch_start:batch_start + BATCH_SIZE]
            batch_inds = unevaluated[batch_start:batch_start + BATCH_SIZE]
            batch_num = batch_start // BATCH_SIZE + 1
            total_batches = (len(batch_items) + BATCH_SIZE - 1) // BATCH_SIZE
            print(f"    📡 배치 {batch_num}/{total_batches} ({len(batch_slice)}개 동시 시뮬)...")

            try:
                results = self.api.simulate_batch(
                    batch_slice,
                    concurrent=5,
                    multi=5,
                    config={"check_submission": True, "check_self_corr": True},
                )
            except Exception as e:
                err_msg = str(e)
                print(f"    ❌ 배치 에러: {err_msg[:80]}")
                # 리전 자체가 무효인 경우 즉시 중단
                if "not available" in err_msg.lower() or "region" in err_msg.lower():
                    raise RegionUnavailableError(f"리전 사용 불가: {err_msg[:120]}")
                for ind in batch_inds:
                    ind.simulated = True
                continue

            # 첫 배치에서 리전 무효 감지: 전부 ERROR + "not available" 메시지
            if batch_num == 1 and results:
                region_err_count = 0
                for r in results:
                    sim_data = r.get("simulate_data", {})
                    status = sim_data.get("status", "")
                    msg = sim_data.get("message", "")
                    if status in ("ERROR", "CANCELLED") and "not available" in msg.lower():
                        region_err_count += 1
                if region_err_count > 0 and region_err_count >= len(results) * 0.8:
                    raise RegionUnavailableError(
                        f"리전 사용 불가 (첫 배치 {region_err_count}/{len(results)}개 에러)"
                    )

            # 결과 매핑 — 순서가 보장 안 될 수 있으므로 expression으로 매칭
            result_map = {}
            for r in results:
                sim_data = r.get("simulate_data", {})
                expr = sim_data.get("regular", "")
                result_map[expr] = r

            for ind in batch_inds:
                ind.simulated = True
                r = result_map.get(ind.expression)
                if r is None:
                    continue

                metrics = self.api.parse_batch_result(r)
                if metrics is None:
                    continue

                ind.metrics = metrics
                ind.alpha_id = metrics.get("alpha_id")
                try:
                    ind.evaluate()
                except (TypeError, ValueError) as e:
                    ind.iqc_score = 0.0
                    continue

                # Surrogate 학습 데이터 추가
                self.surrogate.add_sample(ind.expression, metrics)

                sharpe = float(metrics.get("sharpe") or 0)
                fitness = float(metrics.get("fitness") or 0)
                expr_preview = ind.expression[:50]
                if ind.is_submittable():
                    print(f"    ✅ {expr_preview}... Score={ind.iqc_score:.2f} Sharpe={sharpe:.3f} Fit={fitness:.3f}")
                elif ind.iqc_score > 1.0:
                    print(f"    🔸 {expr_preview}... Score={ind.iqc_score:.2f} Sharpe={sharpe:.3f} Fit={fitness:.3f}")
                else:
                    _, failures = AlphaEvaluator.passes_is_check(
                        metrics, ind.settings.get("delay", 1),
                    )
                    fail_short = ", ".join(f.split("=")[0] for f in failures[:3])
                    print(f"    ❌ {expr_preview}... Sharpe={sharpe:.3f} Fit={fitness:.3f} ({fail_short})")

    # ─── 다음 세대 (SHADE + AOS + ε-Lexicase 하이브리드) ──

    def _next_generation(self, island: Island, config, space, rnd):
        pop = island.population
        pop_size = config["population_size"] // self.NUM_ISLANDS
        elite_count = max(2, int(pop_size * config["elite_ratio"]))

        # NSGA-II 정렬
        evaluated = [ind for ind in pop if ind.simulated and ind.metrics]
        unevaluated = [ind for ind in pop if not ind.simulated or not ind.metrics]

        if evaluated:
            fronts = _fast_non_dominated_sort(evaluated)
            for front in fronts:
                _crowding_distance(front)
            evaluated.sort(key=lambda x: (x.pareto_rank, -x.crowding_distance))

        sorted_pop = evaluated + unevaluated
        new_pop = []

        # 엘리트 보존 (Lexicographic Parsimony: 동점 시 짧은 수식 우선)
        elite_candidates = sorted(
            evaluated,
            key=lambda x: (-x.iqc_score, x.tree.node_count()),
        )
        for ind in elite_candidates[:elite_count]:
            settings = self._build_settings(space, is_multiline=ind.is_multiline)
            elite = Individual(copy.deepcopy(ind.tree), settings)
            elite.metrics = ind.metrics
            elite.iqc_score = ind.iqc_score
            elite.pareto_rank = ind.pareto_rank
            elite.simulated = True
            elite.round_num = rnd
            elite.island_id = island.island_id
            new_pop.append(elite)

        # SHADE 파라미터 추적
        success_F = []
        success_CR = []
        improvements = []
        # 부모-자식 쌍 추적 (평가 후 SHADE/AOS 업데이트용)
        pending_children: list[tuple[Individual, float, float, float, str]] = []

        attempts = 0
        max_attempts = pop_size * 5

        while len(new_pop) < pop_size and attempts < max_attempts:
            attempts += 1

            # AOS로 연산자 선택
            op_name = island.aos.select()
            F = island.shade.sample_F()
            CR = island.shade.sample_CR()

            # ε-Lexicase 또는 NSGA-II 토너먼트로 부모 선택 (50/50)
            if random.random() < 0.5 and evaluated:
                p1 = _epsilon_lexicase_select(sorted_pop)
            else:
                p1 = self._tournament_select_nsga(sorted_pop,
                                                   config["tournament_size"])

            parent_score = p1.iqc_score

            # 연산자 적용
            child_tree = self._apply_operator(
                op_name, p1, sorted_pop, F, CR,
            )

            # 자식의 멀티라인 여부 판단
            child_is_ml = child_tree.is_multiline
            settings = self._build_settings(space, is_multiline=child_is_ml)
            child = Individual(child_tree, settings)
            child.round_num = rnd
            child.island_id = island.island_id
            child.birth_operator = op_name

            if child.expression in self.seen_exprs:
                continue

            # Structural dedup: window/constant만 다른 변형 차단
            sh = child.tree.structural_hash()
            if sh in self._seen_structures:
                continue

            self.seen_exprs.add(child.expression)
            self._seen_structures.add(sh)
            new_pop.append(child)
            # 나중에 평가 후 SHADE/AOS 업데이트를 위해 기록
            pending_children.append((child, parent_score, F, CR, op_name))

        # ── 다양성 강제 주입: 15% 를 새로운 필드 조합 랜덤으로 교체 ──
        diversity_slots = max(2, int(pop_size * 0.15))
        # 현재 population에서 많이 쓰인 필드 파악
        field_freq: dict[str, int] = defaultdict(int)
        for ind in new_pop:
            for f in ind.tree.all_fields():
                field_freq[f] += 1
        # 빈도 상위 필드를 피하는 "anti-field" 그룹 결정
        from alpha_ast import (
            FUNDAMENTAL_FIELDS, ANALYST_FIELDS, SENTIMENT_FIELDS,
            OPTION_FIELDS, INSTITUTION_FIELDS, MODEL_FIELDS,
            RATIO_FIELDS, FIELD_GROUPS,
        )
        overused = set(
            f for f, cnt in field_freq.items()
            if cnt > len(new_pop) * 0.3
        )
        # 덜 쓰인 필드 그룹에서 트리 생성
        rare_groups = []
        for gname, gfields in FIELD_GROUPS.items():
            if gname in ("price", "volume", "return", "market"):
                continue  # 기본 필드는 제외
            overlap = len(overused & set(gfields))
            if overlap < len(gfields) * 0.3:
                rare_groups.append(gname)
        if not rare_groups:
            rare_groups = ["fundamental", "analyst", "sentiment"]
        div_added = 0
        for _ in range(diversity_slots * 3):
            if div_added >= diversity_slots:
                break
            if len(new_pop) >= pop_size:
                # 기존 non-elite 중 score 낮은 걸 교체
                non_elite = [
                    (i, ind) for i, ind in enumerate(new_pop)
                    if i >= elite_count and ind.iqc_score <= 0
                ]
                if not non_elite:
                    break
                replace_idx = random.choice(non_elite)[0]
            else:
                replace_idx = None
            grp = random.choice(rare_groups)
            tree = rand_tree(
                max_depth=config.get("max_depth", 4),
                field_groups=[grp],
            )
            settings = self._build_settings(space, is_multiline=False)
            ind = Individual(tree, settings)
            ind.round_num = rnd
            ind.island_id = island.island_id
            ind.birth_operator = "diversity_inject"
            if ind.expression not in self.seen_exprs:
                sh = ind.tree.structural_hash()
                if sh not in self._seen_structures:
                    self.seen_exprs.add(ind.expression)
                    self._seen_structures.add(sh)
                    if replace_idx is not None:
                        new_pop[replace_idx] = ind
                    else:
                        new_pop.append(ind)
                    div_added += 1
        if div_added > 0:
            print(f"    🌱 다양성 주입: {div_added}개 (희귀 필드 그룹)")

        # 부족하면 랜덤으로 채움
        safety = 0
        while len(new_pop) < pop_size and safety < pop_size * 3:
            safety += 1
            tree = rand_tree(max_depth=config.get("max_depth", 4))
            settings = self._build_settings(space, is_multiline=False)
            ind = Individual(tree, settings)
            ind.round_num = rnd
            ind.island_id = island.island_id
            sh = ind.tree.structural_hash()
            if ind.expression not in self.seen_exprs and sh not in self._seen_structures:
                new_pop.append(ind)
                self.seen_exprs.add(ind.expression)
                self._seen_structures.add(sh)

        # 그래도 부족하면 중복 허용
        while len(new_pop) < pop_size:
            tree = rand_tree(max_depth=config.get("max_depth", 4))
            settings = self._build_settings(space, is_multiline=False)
            ind = Individual(tree, settings)
            ind.round_num = rnd
            ind.island_id = island.island_id
            new_pop.append(ind)

        # 지연 SHADE/AOS 업데이트 콜백 등록
        # (다음 세대 평가 후 _post_generation_update에서 처리)
        island._pending_children = pending_children

        return new_pop[:pop_size]

    def _post_generation_update(self, island: Island):
        """
        세대 평가 후 SHADE 메모리 + AOS 보상 업데이트.
        자식이 부모보다 좋으면 성공으로 기록.
        """
        pending = getattr(island, "_pending_children", [])
        if not pending:
            return

        success_F = []
        success_CR = []
        improvements = []

        for child, parent_score, F, CR, op_name in pending:
            if not child.simulated or not child.metrics:
                # 평가 실패한 자식 → 약한 페널티
                island.aos.update(op_name, -0.1)
                continue

            child.evaluate()
            improvement = float(child.iqc_score or 0) - float(parent_score or 0)

            if improvement > 0:
                # 성공: SHADE 메모리에 기록
                success_F.append(F)
                success_CR.append(CR)
                improvements.append(improvement)
                # AOS 보상 (개선 정도에 비례)
                reward = min(5.0, improvement)
                island.aos.update(op_name, reward)
                self.aos.update(op_name, reward)  # 글로벌 AOS도 업데이트
            else:
                # 실패: 작은 페널티
                island.aos.update(op_name, -0.05)

        # SHADE 메모리 업데이트
        island.shade.update(success_F, success_CR, improvements)

        island._pending_children = []

    def _apply_operator(self, op_name: str, parent: Individual,
                        pop: list, F: float, CR: float) -> Node:
        """AOS가 선택한 연산자 적용"""
        evaluated = [ind for ind in pop if ind.simulated and ind.metrics]

        if op_name == "crossover":
            p2 = self._niche_select(pop, parent, 5)
            return crossover(parent.tree, p2.tree)

        elif op_name == "semantic_crossover":
            p2 = random.choice(evaluated) if evaluated else parent
            return semantic_crossover(parent.tree, p2.tree)

        elif op_name == "de_crossover":
            if len(evaluated) >= 3:
                donors = random.sample(evaluated, 2)
                return de_crossover(parent.tree, donors[0].tree,
                                    donors[1].tree, F)
            return copy.deepcopy(parent.tree)

        elif op_name == "headless_chicken":
            return headless_chicken_crossover(parent.tree)

        elif op_name == "mutate":
            sigma = F * 2  # SHADE의 F를 변이 강도로 활용
            return mutate(parent.tree, sigma)

        elif op_name == "micro_mutate":
            return micro_mutate(parent.tree)

        elif op_name == "hoist":
            return hoist_mutation(parent.tree)

        elif op_name == "shrink":
            return shrink_mutation(parent.tree)

        elif op_name == "multiline_crossover":
            p2 = random.choice(evaluated) if evaluated else parent
            return multiline_crossover(parent.tree, p2.tree)

        elif op_name == "multiline_mutate":
            return multiline_mutate(parent.tree)

        return copy.deepcopy(parent.tree)

    # ─── 선택 연산자 ──────────────────────────────────────

    def _tournament_select_nsga(self, pop, size):
        candidates = random.sample(pop, min(size, len(pop)))
        return min(candidates, key=lambda x: (x.pareto_rank, -x.crowding_distance))

    def _niche_select(self, pop, reference, size):
        candidates = random.sample(pop, min(size * 2, len(pop)))
        best = None
        best_dist = -1
        for c in candidates:
            if c is reference:
                continue
            dist = _structural_distance(c.tree, reference.tree)
            niche_score = dist * 0.4 + (1.0 / (1.0 + c.pareto_rank)) * 0.6
            if niche_score > best_dist:
                best_dist = niche_score
                best = c
        return best or random.choice(candidates)


    # ─── 파라미터 최적화 (그리드 서치) ─────────────────────

    def _optimize_params(self, ind: Individual, space: dict):
        """
        유망 알파의 파라미터 최적화.
        v3: 이전 성공 파라미터 기억 + 스마트 샘플링으로 조합 수 절반.
        """
        best_score = ind.iqc_score
        best_settings = ind.settings.copy()
        expr = ind.expression
        improved = False

        # 스마트 샘플링: 이전 성공 파라미터 근처 우선 탐색
        smart_trials = set()

        # 1) 이전 HoF 알파들의 파라미터 분포에서 샘플 (상위 50%)
        if self.hall_of_fame:
            hof_params = [
                (h.settings.get("decay", 0),
                 h.settings.get("neutralization", "SUBINDUSTRY"),
                 h.settings.get("truncation", 0.08))
                for h in sorted(self.hall_of_fame,
                                key=lambda x: x.iqc_score, reverse=True)[:20]
            ]
            # 빈출 파라미터 조합 직접 사용
            for d, n, t in hof_params[:8]:
                if (d, n, t) != (best_settings.get("decay"),
                                  best_settings.get("neutralization"),
                                  best_settings.get("truncation")):
                    smart_trials.add((d, n, t))

        # 2) 현재 best 근처 미세 조정
        cur_decay = best_settings.get("decay", 0)
        cur_trunc = best_settings.get("truncation", 0.08)
        for d_offset in [-2, 0, 2]:
            for t_offset in [-0.02, 0, 0.02]:
                d = max(0, cur_decay + d_offset)
                t = max(0.01, min(0.10, cur_trunc + t_offset))
                if d in PARAM_RANGES["decay"]:
                    for n in [best_settings.get("neutralization", "SUBINDUSTRY")]:
                        smart_trials.add((d, n, t))

        # 3) 나머지는 랜덤 (총 15개까지)
        max_trials = 15
        safety = 0
        while len(smart_trials) < max_trials and safety < max_trials * 3:
            safety += 1
            decay = random.choice(PARAM_RANGES["decay"])
            neut = random.choice(PARAM_RANGES["neutralization"])
            trunc = random.choice(PARAM_RANGES["truncation"])
            if (decay == best_settings.get("decay")
                    and neut == best_settings.get("neutralization")
                    and trunc == best_settings.get("truncation")):
                continue
            smart_trials.add((decay, neut, trunc))

        trials = list(smart_trials)[:max_trials]

        if not trials:
            print(f"    ⏭️  파라미터 최적화: 조합 없음")
            return

        # 배치 구성
        batch_items = []
        trial_settings = []
        for decay, neut, trunc in trials:
            trial = {**ind.settings, "decay": decay,
                     "neutralization": neut, "truncation": trunc}
            batch_items.append((expr, trial))
            trial_settings.append((decay, neut, trunc, trial))

        print(f"    🔧 파라미터 최적화: {len(batch_items)}개 조합 배치 시뮬...")
        try:
            results = self.api.simulate_batch(
                batch_items, concurrent=5, multi=5,
                config={"check_submission": True, "check_self_corr": True},
            )
        except Exception as e:
            print(f"    ❌ 파라미터 최적화 배치 에러: {str(e)[:80]}")
            return

        for i, r in enumerate(results):
            if i >= len(trial_settings):
                break
            decay, neut, trunc, trial = trial_settings[i]
            metrics = self.api.parse_batch_result(r)
            if metrics is None:
                continue

            tmp = Individual(copy.deepcopy(ind.tree), trial)
            tmp.metrics = metrics
            tmp.evaluate()

            if tmp.iqc_score > best_score:
                best_score = tmp.iqc_score
                best_settings = trial.copy()
                improved = True

                tmp.alpha_id = metrics.get("alpha_id")
                tmp.simulated = True
                tmp.round_num = ind.round_num
                self._add_hall_of_fame(tmp)
                self.map_elites.try_add(tmp)

                if tmp.is_submittable():
                    self._try_submit(tmp)

                print(f"      🔧 개선! decay={decay} neut={neut} "
                      f"trunc={trunc} → Score={best_score:.2f}")

        if improved:
            ind.settings = best_settings
            print(f"    ✅ 파라미터 최적화 완료: Score {ind.iqc_score:.2f} → {best_score:.2f}")
        else:
            print(f"    ⏭️  파라미터 최적화: 개선 없음")

    # ─── 카타클리즘 (다양성 주입) ──────────────────────────

    def _cataclysm(self, pop: list[Individual], config: dict, space: dict):
        if not pop:
            return

        current_round = pop[0].round_num if pop else 0
        pop.sort(key=lambda x: (x.pareto_rank, -x.crowding_distance))
        keep = len(pop) // 2
        survivors = list(pop[:keep])  # 복사본 생성

        max_depth = config.get("max_depth", 4)

        new_inds = []
        target = len(pop) - keep

        # MAP-Elites에서 다양한 시드 주입 (30%)
        map_inject = int(target * 0.3)
        map_injected = 0
        if self.map_elites.size > 0:
            map_seeds = self.map_elites.sample(map_inject)
            for seed in map_seeds:
                tree = mutate(copy.deepcopy(seed.tree), 1.5)
                settings = self._build_settings(space, is_multiline=tree.is_multiline)
                ind = Individual(tree, settings)
                ind.round_num = current_round
                if ind.expression not in self.seen_exprs:
                    new_inds.append(ind)
                    self.seen_exprs.add(ind.expression)
                    map_injected += 1

        # 멀티라인 주입 (15%)
        ml_inject = int(target * 0.15)
        ml_injected = 0
        for _ in range(ml_inject):
            tree = rand_multiline(max_depth=min(max_depth + 1, 6))
            settings = self._build_settings(space, is_multiline=True)
            ind = Individual(tree, settings)
            ind.round_num = current_round
            if ind.expression not in self.seen_exprs:
                new_inds.append(ind)
                self.seen_exprs.add(ind.expression)
                ml_injected += 1

        # 나머지는 전략 + 랜덤
        safety = 0
        while len(new_inds) < target and safety < target * 3:
            safety += 1
            if self.strategies and random.random() < 0.4:
                tree = random.choice(self.strategies)()
            else:
                depth = random.choice([2, 3, max_depth])
                tree = rand_tree(max_depth=depth)
            settings = self._build_settings(space, is_multiline=tree.is_multiline)
            ind = Individual(tree, settings)
            ind.round_num = current_round
            if ind.expression not in self.seen_exprs:
                new_inds.append(ind)
                self.seen_exprs.add(ind.expression)

        pop.clear()
        pop.extend(survivors + new_inds)
        print(f"    💥 카타클리즘: {keep}개 보존 + {len(new_inds)}개 신규 "
              f"(MAP시드 {map_injected}개, 멀티라인 {ml_injected}개)")

    # ─── 명예의 전당 ───────────────────────────────────────

    def _add_hall_of_fame(self, ind: Individual):
        expr = ind.expression
        struct_hash = ind.tree.structural_hash()

        # self-corr > 0.55면 HoF 진입 차단 (제출 불가능한 알파는 의미 없음)
        self_corr = (ind.metrics or {}).get("self_correlation") or 0
        if self_corr and self_corr > MAX_SELF_CORRELATION:
            return

        for i, existing in enumerate(self.hall_of_fame):
            # 완전 동일 수식
            if existing.expression == expr:
                if ind.iqc_score > existing.iqc_score:
                    self.hall_of_fame[i] = ind
                return
            # 구조 동일 (window/상수만 다른 변형) → 점수 높은 쪽만 유지
            if existing.tree.structural_hash() == struct_hash:
                if ind.iqc_score > existing.iqc_score:
                    self.hall_of_fame[i] = ind
                return

        self.hall_of_fame.append(ind)
        if len(self.hall_of_fame) > 100:
            self.hall_of_fame.sort(key=lambda x: x.iqc_score, reverse=True)
            self.hall_of_fame = self.hall_of_fame[:100]

    # ─── 근접 탈락 ─────────────────────────────────────────

    def _add_near_miss(self, ind: Individual):
        """아쉽게 탈락한 알파 추적 (0.5 < score < 1.5)"""
        expr = ind.expression
        struct_hash = ind.tree.structural_hash()
        for i, existing in enumerate(self.near_misses):
            if existing.expression == expr:
                return
            if existing.tree.structural_hash() == struct_hash:
                if ind.iqc_score > existing.iqc_score:
                    self.near_misses[i] = ind
                return
        self.near_misses.append(ind)
        if len(self.near_misses) > 50:
            self.near_misses.sort(key=lambda x: x.iqc_score, reverse=True)
            self.near_misses = self.near_misses[:50]

    # ─── 파레토 아카이브 ───────────────────────────────────

    def _add_pareto_archive(self, ind: Individual):
        new_obj = ind.objectives
        self.pareto_archive = [
            a for a in self.pareto_archive
            if not _dominates(new_obj, a.objectives)
        ]
        for a in self.pareto_archive:
            if _dominates(a.objectives, new_obj):
                return
        if ind.expression in {a.expression for a in self.pareto_archive}:
            return
        self.pareto_archive.append(ind)
        if len(self.pareto_archive) > 50:
            _crowding_distance(self.pareto_archive)
            self.pareto_archive.sort(key=lambda x: -x.crowding_distance)
            self.pareto_archive = self.pareto_archive[:50]

    # ─── 제출 ──────────────────────────────────────────────

    def _try_submit(self, ind: Individual):
        if ind.submitted or not ind.alpha_id:
            return
        if ind.expression in {s.expression for s in self.submitted_alphas}:
            print(f"      ⏭️  이미 제출된 수식")
            return
        try:
            result = self.api.submit_alpha(ind.alpha_id)
        except Exception as e:
            print(f"      ❌ 제출 에러: {str(e)[:60]}")
            return
        if result.get("success"):
            ind.submitted = True
            self.submitted_alphas.append(ind)
            print(f"      🎉 제출 성공! (총 {len(self.submitted_alphas)}개)")
            # AOS 보상: 글로벌에만 (island AOS는 _post_generation_update에서 처리)
            if ind.birth_operator != "random":
                self.aos.update(ind.birth_operator, 10.0)
            # 즉시 체크포인트 저장
            self._save_checkpoint(-1)
        else:
            reason = result.get("reason", "알 수 없음")
            print(f"      ❌ 제출 실패: {reason}")

    # ─── 결과 저장 ─────────────────────────────────────────

    def _save_final(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(self.results_dir, f"evolution_{timestamp}.json")

        # AOS 통계
        aos_stats = self.aos.get_stats()

        data = {
            "timestamp": timestamp,
            "version": "v4_island_lexicase_de_shade_map_surrogate",
            "hall_of_fame": [
                {
                    "expression": ind.expression,
                    "iqc_score": ind.iqc_score,
                    "metrics": ind.metrics,
                    "settings": ind.settings,
                    "submitted": ind.submitted,
                    "round": ind.round_num,
                    "birth_operator": ind.birth_operator,
                }
                for ind in sorted(self.hall_of_fame,
                                   key=lambda x: x.iqc_score, reverse=True)
            ],
            "submitted_alphas": [
                {
                    "expression": ind.expression,
                    "alpha_id": ind.alpha_id,
                    "iqc_score": ind.iqc_score,
                    "metrics": ind.metrics,
                    "settings": ind.settings,
                }
                for ind in self.submitted_alphas
            ],
            "map_elites": {
                "coverage": self.map_elites.coverage(),
                "size": self.map_elites.size,
                "cells": {
                    f"{k[0]}_{k[1]}": {
                        "expression": v.expression,
                        "iqc_score": v.iqc_score,
                        "metrics": v.metrics,
                        "settings": v.settings,
                    }
                    for k, v in self.map_elites.grid.items()
                },
            },
            "operator_stats": aos_stats,
            "round_history": self.round_history,
            "total_simulations": self.api.sim_count,
            "total_submissions": self.api.submit_count,
            # v4 신규 모듈 통계
            "pattern_learner": self.pattern_learner.get_stats(),
            "surrogate": self.surrogate.get_stats(),
            "field_explorer": self.field_explorer.get_stats(),
        }

        # Atomic write: temp file → os.replace
        import tempfile
        dir_name = os.path.dirname(filepath) or "."
        fd, tmp_path = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2, default=str)
            os.replace(tmp_path, filepath)
        except BaseException:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

        print(f"\n💾 결과 저장: {filepath}")
    def _save_checkpoint(self, rnd: int, region: str = ""):
        """라운드 끝날 때마다 중간 저장 (크래시 대비) — atomic write"""
        filepath = os.path.join(self.results_dir, "checkpoint_latest.json")
        aos_stats = self.aos.get_stats()
        data = {
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "type": "checkpoint",
            "last_round": rnd,
            "last_region": region,
            "hall_of_fame": [
                {
                    "expression": ind.expression,
                    "iqc_score": ind.iqc_score,
                    "metrics": ind.metrics,
                    "settings": ind.settings,
                    "submitted": ind.submitted,
                    "round": ind.round_num,
                    "birth_operator": ind.birth_operator,
                }
                for ind in sorted(self.hall_of_fame,
                                   key=lambda x: x.iqc_score, reverse=True)
            ],
            "submitted_alphas": [
                {
                    "expression": ind.expression,
                    "alpha_id": ind.alpha_id,
                    "iqc_score": ind.iqc_score,
                    "metrics": ind.metrics,
                    "settings": ind.settings,
                }
                for ind in self.submitted_alphas
            ],
            "map_elites": {
                "coverage": self.map_elites.coverage(),
                "size": self.map_elites.size,
                "cells": {
                    f"{k[0]}_{k[1]}": {
                        "expression": v.expression,
                        "iqc_score": v.iqc_score,
                        "metrics": v.metrics,
                        "settings": v.settings,
                    }
                    for k, v in self.map_elites.grid.items()
                },
            },
            "operator_stats": aos_stats,
            "round_history": self.round_history,
            "near_misses": [
                {
                    "expression": ind.expression,
                    "iqc_score": ind.iqc_score,
                    "metrics": ind.metrics,
                    "settings": ind.settings,
                    "round": ind.round_num,
                    "birth_operator": ind.birth_operator,
                }
                for ind in sorted(self.near_misses,
                                   key=lambda x: x.iqc_score, reverse=True)[:30]
            ],
        }
        try:
            import tempfile
            dir_name = os.path.dirname(filepath) or "."
            fd, tmp_path = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2, default=str)
                os.replace(tmp_path, filepath)
            except BaseException:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
            print(f"  💾 체크포인트 저장 (라운드 {rnd})")
        except Exception:
            pass

    # ─── 최종 요약 ─────────────────────────────────────────

    def _print_final_summary(self):
        print(f"\n{'='*65}")
        print(f"📊 최종 요약 (v4 Island+Lexicase+DE+SHADE+MAP+Surrogate)")
        print(f"{'='*65}")
        print(f"  시뮬레이션: {self.api.sim_count}회")
        print(f"  명예의 전당: {len(self.hall_of_fame)}개")
        print(f"  파레토 아카이브: {len(self.pareto_archive)}개")
        print(f"  MAP-Elites: {self.map_elites.size}개 "
              f"(커버리지 {self.map_elites.coverage():.1%})")
        print(f"  제출 성공: {len(self.submitted_alphas)}개")

        # v4 모듈 통계
        surr = self.surrogate.get_stats()
        print(f"\n  🤖 Surrogate: {surr['samples']}샘플 | "
              f"{'학습완료' if surr['trained'] else '미학습'} | {surr['backend']}")
        pl = self.pattern_learner.get_stats()
        print(f"  🧠 패턴학습: {pl['total_analyzed']}개 분석 | "
              f"필드 {pl['unique_fields']}종 | 연산자 {pl['unique_operators']}종")
        fe = self.field_explorer.get_stats()
        if fe['total_fields'] > 0:
            print(f"  🔍 필드탐색: {fe['tested']}개 테스트 | "
                  f"유망 {fe['promising']}개 | 실패 {fe['failed']}개")

        # AOS 통계
        stats = self.aos.get_stats()
        if any(v > 0 for v in stats.values()):
            print(f"\n  🎯 연산자 성과:")
            for op, reward in sorted(stats.items(), key=lambda x: -x[1]):
                bar = "█" * int(reward * 5)
                print(f"    {op:20s} {reward:.2f} {bar}")

        if self.hall_of_fame:
            top = sorted(self.hall_of_fame,
                         key=lambda x: x.iqc_score, reverse=True)[:5]
            print(f"\n  🏆 Top 5 알파:")
            for i, ind in enumerate(top, 1):
                expr_short = ind.expression[:60]
                print(f"    {i}. Score={ind.iqc_score:.2f} | "
                      f"{self.evaluator.format_metrics(ind.metrics)}")
                print(f"       {expr_short}...")
                print(f"       (연산자: {ind.birth_operator})")

        if self.submitted_alphas:
            print(f"\n  ✅ 제출된 알파:")
            for ind in self.submitted_alphas:
                print(f"    - {ind.expression[:60]}... "
                      f"(Score={ind.iqc_score:.2f}, ID={ind.alpha_id})")

        print(f"{'='*65}")
