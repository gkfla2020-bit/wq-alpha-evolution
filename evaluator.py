"""
알파 평가기
BRAIN 플랫폼의 실제 IS Check 결과를 직접 활용
IQC 점수 최적화를 위한 복합 피트니스 계산
"""

import math
import re
from config import MAX_SELF_CORRELATION


class AlphaEvaluator:
    """알파 평가 및 제출 가능 여부 판단"""

    @staticmethod
    def passes_is_check(metrics: dict, delay: int = 1) -> tuple[bool, list[str]]:
        """
        BRAIN IS Check 통과 여부
        BRAIN API의 all_checks_pass를 우선 사용하고,
        없으면 Sharpe 기반 간이 판단
        """
        # BRAIN API에서 직접 받은 체크 결과가 있으면 그걸 사용
        if "all_checks_pass" in metrics:
            if metrics["all_checks_pass"]:
                return True, []
            # 실패 사유 추출
            failures = []
            for name, check in metrics.get("checks", {}).items():
                if check.get("result") not in ("PASS", "WARNING"):
                    val = check.get("value", "?")
                    lim = check.get("limit", "?")
                    failures.append(f"{name}={val} (limit={lim})")
            if not failures:
                failures.append("IS check 미통과")
            return False, failures

        # API 결과 없으면 간이 판단 (Sharpe 기반)
        sharpe = metrics.get("sharpe") or 0
        min_sharpe = 1.25 if delay == 0 else 0.58
        if sharpe < min_sharpe:
            return False, [f"sharpe={sharpe:.3f} (필요: >={min_sharpe})"]
        return True, []

    @staticmethod
    def is_submittable(metrics: dict, delay: int = 1) -> tuple[bool, list[str]]:
        """최종 제출 가능 여부"""
        passed, failures = AlphaEvaluator.passes_is_check(metrics, delay)

        self_corr = metrics.get("self_correlation", 0)
        if self_corr is None:
            self_corr = 0
        if self_corr > MAX_SELF_CORRELATION:
            passed = False
            failures.append(f"self_correlation={self_corr:.4f}")

        return passed, failures

    @staticmethod
    def compute_iqc_score(metrics: dict, delay: int = 1, expression: str = "") -> float:
        """
        IQC 점수: Sharpe 중심 + 보조 지표 가중합 + MDL 복잡도 페널티
        BRAIN IS check 통과 여부에 따라 점수 차등
        """
        sharpe = metrics.get("sharpe") or 0
        fitness = metrics.get("fitness") or 0
        turnover = metrics.get("turnover") or 1
        returns = metrics.get("returns") or 0
        drawdown = metrics.get("drawdown") or -1
        os_sharpe = metrics.get("os_sharpe") or 0
        os_fitness = metrics.get("os_fitness") or 0

        passed, _ = AlphaEvaluator.passes_is_check(metrics, delay)

        if not passed:
            # 미통과지만 Sharpe 높으면 진화 가치 있음
            return max(0, sharpe * 0.5 + fitness * 0.3)

        score = 0.0
        score += sharpe * 4.0
        score += fitness * 3.0
        score += max(0, returns) * 12.0
        score += max(0, 0.7 - turnover) * 4.0
        score += max(0, drawdown + 0.20) * 3.0

        if os_sharpe > 0:
            score += os_sharpe * 3.0
        if os_fitness > 0:
            score += os_fitness * 2.0

        # IS/OS 일관성
        if sharpe > 0 and os_sharpe > 0:
            consistency = os_sharpe / sharpe
            if consistency > 0.5:
                score += consistency * 5.0

        # MDL 복잡도 페널티 (정보이론 기반)
        if expression:
            mdl_penalty = AlphaEvaluator.compute_mdl_penalty(expression)
            score *= (1.0 - mdl_penalty)

        # Self-Correlation 페널티: 높을수록 제출 불가 → 점수 대폭 감소
        self_corr = metrics.get("self_correlation") or 0
        if self_corr is None:
            self_corr = 0
        if self_corr > MAX_SELF_CORRELATION:
            # self-corr 0.55 초과 시 점수를 최대 80% 깎음
            # 0.55 → 0% 감소, 1.0 → 80% 감소
            corr_penalty = min(0.80, (self_corr - MAX_SELF_CORRELATION) / 0.45 * 0.80)
            score *= (1.0 - corr_penalty)

        return max(0, score)

    @staticmethod
    def compute_portfolio_value(alphas: list[dict]) -> float:
        if not alphas:
            return 0.0
        total = 0.0
        for alpha in alphas:
            metrics = alpha.get("metrics", {})
            score = AlphaEvaluator.compute_iqc_score(
                metrics, delay=alpha.get("settings", {}).get("delay", 1),
            )
            self_corr = metrics.get("self_correlation", 0.5)
            diversity_bonus = max(0, 1.0 - self_corr)
            total += score * (1.0 + diversity_bonus * 0.5)
        return total

    @staticmethod
    def format_metrics(metrics: dict) -> str:
        parts = [
            f"Sharpe={metrics.get('sharpe') or 0:.3f}",
            f"Fit={metrics.get('fitness') or 0:.3f}",
            f"TO={metrics.get('turnover') or 0:.3f}",
            f"Ret={metrics.get('returns') or 0:.4f}",
            f"DD={metrics.get('drawdown') or 0:.3f}",
        ]
        if metrics.get("os_sharpe"):
            parts.append(f"OS_Sharpe={metrics['os_sharpe']:.3f}")
        return " | ".join(parts)
    @staticmethod
    def compute_mdl_penalty(expression: str) -> float:
        """
        Minimum Description Length (MDL) 기반 복잡도 페널티.

        수식의 정보량을 추정하여 과적합 위험이 높은 복잡한 수식에 페널티 부여.
        L(H) = 수식 기술 길이, L(D|H) = 데이터 적합도 (Sharpe로 대체)
        MDL = L(H) + L(D|H) 최소화

        반환: 0.0 ~ 0.25 사이의 페널티 비율
        """
        # 수식 기술 길이 추정
        expr_len = len(expression)
        n_ops = expression.count("(")
        n_fields = len(set(re.findall(r'[a-z][a-z0-9_]+', expression)))

        # 윈도우 파라미터 수
        windows = re.findall(r',\s*(\d+)\)', expression)
        n_params = len(windows)

        # 멀티라인 변수 수
        n_vars = expression.count(";")

        # 정보량 (bits): log2(가능한 수식 공간 크기)
        # 각 노드는 ~5bit (연산자 선택), 각 필드는 ~7bit, 각 윈도우는 ~4bit
        description_length = n_ops * 5 + n_fields * 7 + n_params * 4 + n_vars * 10

        # 복잡도 임계값: 80bits 이하는 페널티 없음, 이후 선형 증가
        threshold = 80
        max_penalty = 0.25

        if description_length <= threshold:
            return 0.0

        excess = description_length - threshold
        penalty = min(max_penalty, excess / 400)  # 480bits에서 최대 페널티
        return penalty


