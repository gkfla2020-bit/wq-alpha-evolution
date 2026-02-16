"""
데이터필드 자동 탐색기 (Field Explorer)

datafields_usa.csv에서 현재 사용 중이지 않은 필드를 자동으로 발견하고,
유망한 필드를 alpha_ast의 필드 풀에 동적으로 추가한다.

전략:
1. CSV에서 전체 필드 목록 로드
2. 현재 alpha_ast에서 사용 중인 필드 집합 파악
3. 미사용 필드를 카테고리별로 분류
4. 각 카테고리에서 샘플링하여 간단한 알파 수식으로 테스트
5. Sharpe > 0인 필드를 "유망 필드 풀"에 추가
"""

import csv
import os
import random
import re
from collections import defaultdict


# alpha_ast.py에 정의된 기본 필드들
KNOWN_FIELDS = {
    "open", "close", "high", "low", "volume", "vwap", "returns",
    "adv20", "cap", "sharesout", "split_factor",
    "market_cap", "enterprise_value", "pe_ratio", "pb_ratio",
    "ps_ratio", "dividend_yield", "debt_to_equity", "current_ratio",
    "roe", "roa", "gross_margin", "operating_margin", "net_margin",
    "revenue", "ebitda", "net_income", "free_cash_flow",
    "total_debt", "total_assets", "book_value",
    "earnings_yield", "sales_yield", "cashflow_yield",
    "analyst_rating", "target_price", "earnings_surprise",
    "short_interest", "institutional_ownership",
    "implied_volatility", "put_call_ratio",
    "beta", "correlation",
}


class FieldExplorer:
    """데이터필드 자동 탐색 및 유망 필드 발견"""

    def __init__(self, csv_path: str = "results/datafields_usa.csv"):
        self.csv_path = csv_path
        self.all_fields: dict[str, dict] = {}  # field_id → metadata
        self.categories: dict[str, list[str]] = defaultdict(list)
        self.tested_fields: set[str] = set()
        self.promising_fields: dict[str, float] = {}  # field → best_sharpe
        self.failed_fields: set[str] = set()
        self._loaded = False

    def load_fields(self) -> bool:
        """CSV에서 필드 목록 로드"""
        if not os.path.exists(self.csv_path):
            print(f"  ⚠️  {self.csv_path} 없음. BRAIN API로 다운로드 필요.")
            return False

        try:
            with open(self.csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    field_id = row.get("id", row.get("fieldId", row.get("name", "")))
                    if not field_id:
                        continue
                    self.all_fields[field_id] = row
                    # 카테고리 분류
                    cat = row.get("category", row.get("dataset", "unknown"))
                    self.categories[cat].append(field_id)
        except Exception as e:
            print(f"  ⚠️  필드 로딩 실패: {e}")
            return False

        self._loaded = True
        return True

    def discover_unused(self) -> list[str]:
        """현재 미사용 필드 목록 반환"""
        if not self._loaded:
            self.load_fields()
        unused = set(self.all_fields.keys()) - KNOWN_FIELDS - self.tested_fields
        return list(unused)

    def sample_untested(self, n: int = 10, category: str | None = None) -> list[str]:
        """미테스트 필드에서 n개 샘플링"""
        if not self._loaded:
            self.load_fields()

        if category and category in self.categories:
            pool = [f for f in self.categories[category]
                    if f not in self.tested_fields and f not in self.failed_fields]
        else:
            pool = [f for f in self.all_fields
                    if f not in self.tested_fields and f not in self.failed_fields]

        return random.sample(pool, min(n, len(pool)))

    def generate_test_expressions(self, field: str) -> list[str]:
        """
        필드 하나에 대해 간단한 테스트 수식 생성.
        빠른 스크리닝용이므로 단순한 구조만 사용.
        """
        exprs = [
            f"rank(ts_delta({field}, 5))",
            f"-1 * rank(ts_delta({field}, 10))",
            f"rank(ts_zscore({field}, 20))",
            f"-1 * ts_decay_linear(ts_delta({field}, 5), 10)",
            f"rank({field} / ts_mean({field}, 20) - 1)",
            f"-1 * rank(ts_std_dev({field}, 20))",
            f"rank(ts_av_diff({field}, 20))",
            f"group_rank(ts_delta({field}, 5), subindustry)",
        ]
        return exprs

    def record_result(self, field: str, sharpe: float):
        """테스트 결과 기록"""
        self.tested_fields.add(field)
        if sharpe > 0.3:
            self.promising_fields[field] = max(
                self.promising_fields.get(field, 0), sharpe,
            )
        elif sharpe <= -0.5:
            self.failed_fields.add(field)

    def get_promising(self, n: int = 20) -> list[str]:
        """유망 필드 상위 n개 반환"""
        sorted_fields = sorted(
            self.promising_fields.items(), key=lambda x: -x[1],
        )
        return [f for f, _ in sorted_fields[:n]]

    def get_stats(self) -> dict:
        return {
            "total_fields": len(self.all_fields),
            "categories": len(self.categories),
            "tested": len(self.tested_fields),
            "promising": len(self.promising_fields),
            "failed": len(self.failed_fields),
            "top_promising": list(self.promising_fields.items())[:5],
        }
