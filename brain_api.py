"""
WorldQuant BRAIN API 클라이언트
ACE API [Gold] 라이브러리 기반 래퍼
"""

import sys
import os
import time
import logging

logger = logging.getLogger("brain_api")

# ACE API 라이브러리 경로 추가
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "ACE API [Gold]"))

from ace_lib import (
    start_session,
    generate_alpha,
    simulate_single_alpha,
    simulate_alpha_list,
    simulate_alpha_list_multi,
    get_specified_alpha_stats,
    get_simulation_result_json,
    get_check_submission,
    check_self_corr_test,
    check_prod_corr_test,
    get_datafields,
    get_datasets,
    get_operators,
    set_alpha_properties,
    check_session_and_relogin,
    DEFAULT_CONFIG,
)
from helpful_functions import prettify_result


class BrainAPI:
    """ACE API Gold 기반 BRAIN 클라이언트"""

    def __init__(self):
        self.session = start_session()
        self._sim_count = 0
        self._submit_count = 0
        print("✅ BRAIN 세션 시작 완료")

    def _ensure_session(self):
        self.session = check_session_and_relogin(self.session)

    # ─── 시뮬레이션 ─────────────────────────────────────────

    def simulate(self, expression: str, settings: dict) -> dict | None:
        """
        단일 알파 시뮬레이션

        Args:
            expression: FastExpression 또는 Regular Expression 수식
            settings: region, universe, delay, decay, neutralization, truncation, language 등

        Returns:
            알파 결과 dict 또는 실패 시 None
        """
        self._ensure_session()

        # language 설정: REGULAR이면 멀티라인 알파
        language = settings.get("language", "FASTEXPR")
        alpha_type = "REGULAR" if language == "REGULAR" else "REGULAR"

        alpha_data = generate_alpha(
            regular=expression,
            alpha_type=alpha_type,
            region=settings.get("region", "USA"),
            universe=settings.get("universe", "TOP3000"),
            delay=settings.get("delay", 1),
            decay=settings.get("decay", 0),
            neutralization=settings.get("neutralization", "INDUSTRY"),
            truncation=settings.get("truncation", 0.08),
            pasteurization=settings.get("pasteurization", "ON"),
            unit_handling=settings.get("unitHandling", "VERIFY"),
            nan_handling=settings.get("nanHandling", "OFF"),
        )

        result = simulate_single_alpha(self.session, alpha_data)
        self._sim_count += 1

        alpha_id = result.get("alpha_id")
        if alpha_id is None:
            return None

        # 상세 결과 조회
        detail = get_simulation_result_json(self.session, alpha_id)
        if not detail:
            return None

        return self._parse_result(detail, alpha_id)

    def simulate_batch(
        self,
        expressions: list[tuple[str, dict]],
        concurrent: int = 3,
        multi: int = 3,
        config: dict | None = None,
    ) -> list[dict]:
        """
        배치 시뮬레이션 (멀티 시뮬레이션 지원)
        
        Args:
            expressions: [(expression, settings), ...] 리스트
            concurrent: 동시 시뮬레이션 수
            multi: 멀티 시뮬레이션 묶음 수
            config: 시뮬레이션 후 처리 설정
            
        Returns:
            결과 리스트
        """
        self._ensure_session()

        sim_config = config or {
            "check_submission": True,
            "check_self_corr": True,
        }

        alpha_list = []
        for expr, settings in expressions:
            alpha_data = generate_alpha(
                regular=expr,
                alpha_type="REGULAR",
                region=settings.get("region", "USA"),
                universe=settings.get("universe", "TOP3000"),
                delay=settings.get("delay", 1),
                decay=settings.get("decay", 0),
                neutralization=settings.get("neutralization", "INDUSTRY"),
                truncation=settings.get("truncation", 0.08),
            )
            alpha_list.append(alpha_data)

        self._sim_count += len(alpha_list)

        if len(alpha_list) >= 10 and multi >= 2:
            results = simulate_alpha_list_multi(
                self.session,
                alpha_list,
                limit_of_concurrent_simulations=concurrent,
                limit_of_multi_simulations=multi,
                simulation_config=sim_config,
            )
        else:
            results = simulate_alpha_list(
                self.session,
                alpha_list,
                limit_of_concurrent_simulations=concurrent,
                simulation_config=sim_config,
            )

        return results

    def parse_batch_result(self, result: dict) -> dict | None:
        """simulate_batch 결과 하나를 내부 metrics 형태로 변환"""
        alpha_id = result.get("alpha_id")
        if alpha_id is None:
            return None

        is_stats = result.get("is_stats")
        is_tests = result.get("is_tests")

        # is_stats는 DataFrame — 첫 행을 dict로
        if is_stats is not None and not is_stats.empty:
            row = is_stats.iloc[0].to_dict()
        else:
            return None

        # is_tests DataFrame → all_checks_pass 판정
        all_pass = False
        checks_dict = {}
        if is_tests is not None and not is_tests.empty:
            for _, tr in is_tests.iterrows():
                name = tr.get("test", tr.get("name", ""))
                res = tr.get("result", "")
                checks_dict[name] = {
                    "result": res,
                    "value": tr.get("value"),
                    "limit": tr.get("limit"),
                }
            non_warn = is_tests[is_tests["result"] != "WARNING"] if "result" in is_tests.columns else is_tests
            all_pass = (non_warn["result"] == "PASS").all() if not non_warn.empty else False

        return {
            "alpha_id": alpha_id,
            "sharpe": float(row.get("sharpe") or 0),
            "fitness": float(row.get("fitness") or 0),
            "turnover": float(row.get("turnover") or 0),
            "returns": float(row.get("returns") or 0),
            "drawdown": float(row.get("drawdown") or 0),
            "margin": float(row.get("margin") or 0),
            "long_count": int(row.get("longCount") or row.get("long_count") or 0),
            "short_count": int(row.get("shortCount") or row.get("short_count") or 0),
            "pnl": float(row.get("pnl") or 0),
            "os_sharpe": 0,
            "os_fitness": 0,
            "os_returns": 0,
            "checks": checks_dict,
            "all_checks_pass": all_pass,
            "train": result.get("train", {}),
            "test": result.get("test", {}),
            "settings": {},
        }

    def _parse_result(self, detail: dict, alpha_id: str) -> dict:
        """알파 상세 결과 파싱"""
        is_data = detail.get("is", {})
        os_data = detail.get("os", {})
        is_checks = is_data.get("checks", [])

        # checks를 dict로 변환
        checks_dict = {}
        for check in is_checks:
            checks_dict[check.get("name", "")] = {
                "result": check.get("result", ""),
                "value": check.get("value"),
                "limit": check.get("limit"),
            }

        return {
            "alpha_id": alpha_id,
            # IS 지표 (None → 0 방어)
            "sharpe": is_data.get("sharpe") or 0,
            "fitness": is_data.get("fitness") or 0,
            "turnover": is_data.get("turnover") or 0,
            "returns": is_data.get("returns") or 0,
            "drawdown": is_data.get("drawdown") or 0,
            "margin": is_data.get("margin") or 0,
            "long_count": is_data.get("longCount") or 0,
            "short_count": is_data.get("shortCount") or 0,
            "pnl": is_data.get("pnl") or 0,
            # OS 지표
            "os_sharpe": (os_data.get("sharpe") or 0) if isinstance(os_data, dict) else 0,
            "os_fitness": (os_data.get("fitness") or 0) if isinstance(os_data, dict) else 0,
            "os_returns": (os_data.get("returns") or 0) if isinstance(os_data, dict) else 0,
            # 체크 결과
            "checks": checks_dict,
            "all_checks_pass": all(c.get("result") == "PASS" for c in is_checks if c.get("result") != "WARNING"),
            # 기타
            "train": detail.get("train", {}),
            "test": detail.get("test", {}),
            "settings": detail.get("settings", {}),
        }

    # ─── 체크 & 제출 ──────────────────────────────────────

    def check_submission(self, alpha_id: str) -> dict:
        """알파 제출 가능 여부 체크 (IS checks)"""
        self._ensure_session()
        checks_df = get_check_submission(self.session, alpha_id)
        if checks_df.empty:
            return {"submittable": False, "checks": {}}

        all_pass = (checks_df["result"] == "PASS").all()
        return {
            "submittable": all_pass,
            "checks": checks_df.to_dict("records"),
        }

    def check_self_correlation(self, alpha_id: str, threshold: float = 0.7) -> dict:
        """Self-correlation 체크"""
        self._ensure_session()
        result_df = check_self_corr_test(self.session, alpha_id, threshold)
        if result_df.empty:
            return {"pass": True, "value": 0}
        row = result_df.iloc[0]
        return {
            "pass": row.get("result") == "PASS",
            "value": row.get("value", 0),
        }

    def check_prod_correlation(self, alpha_id: str, threshold: float = 0.7) -> dict:
        """Production correlation 체크"""
        self._ensure_session()
        result_df = check_prod_corr_test(self.session, alpha_id, threshold)
        if result_df.empty:
            return {"pass": True, "value": None}
        row = result_df.iloc[0]
        return {
            "pass": row.get("result") == "PASS",
            "value": row.get("value"),
        }

    def submit_alpha(self, alpha_id: str) -> dict:
        """알파 제출"""
        self._ensure_session()

        # 1. IS check
        sub_check = self.check_submission(alpha_id)
        if not sub_check["submittable"]:
            return {"success": False, "reason": "IS check 미통과", "checks": sub_check}

        # 2. Self-correlation check
        self_corr = self.check_self_correlation(alpha_id)
        if not self_corr["pass"]:
            return {"success": False, "reason": f"self-corr={self_corr['value']:.3f}"}

        # 3. 제출
        resp = self.session.post(f"https://api.worldquantbrain.com/alphas/{alpha_id}/submit")
        success = resp.status_code in (200, 201)
        if success:
            self._submit_count += 1

        return {
            "success": success,
            "status_code": resp.status_code,
            "reason": "제출 성공" if success else f"제출 실패 ({resp.status_code})",
        }

    # ─── 데이터 조회 ───────────────────────────────────────

    def get_datafields(self, region: str = "USA", delay: int = 1, universe: str = "TOP3000") -> list:
        """사용 가능한 데이터 필드 목록"""
        self._ensure_session()
        df = get_datafields(self.session, region=region, delay=delay, universe=universe)
        return df.to_dict("records") if not df.empty else []

    def get_datasets(self, region: str = "USA", delay: int = 1, universe: str = "TOP3000") -> list:
        """사용 가능한 데이터셋 목록"""
        self._ensure_session()
        df = get_datasets(self.session, region=region, delay=delay, universe=universe)
        return df.to_dict("records") if not df.empty else []

    def get_operators(self) -> list:
        """사용 가능한 연산자 목록"""
        self._ensure_session()
        df = get_operators(self.session)
        return df.to_dict("records") if not df.empty else []

    # ─── 유틸 ──────────────────────────────────────────────

    def prettify_results(self, results: list) -> "pd.DataFrame":
        """결과 리스트를 보기 좋은 DataFrame으로 변환"""
        return prettify_result(results)

    @property
    def sim_count(self) -> int:
        return self._sim_count

    @property
    def submit_count(self) -> int:
        return self._submit_count
