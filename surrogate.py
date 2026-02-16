"""
Surrogate Model (대리 모델)

BRAIN API 호출이 병목이므로, 수식의 구조적 특징으로부터
Sharpe/Fitness를 예측하는 경량 모델을 학습한다.
API 호출 전에 유망한 후보만 필터링하여 평가 효율을 대폭 향상.

특징 추출:
- 수식 깊이, 노드 수, 필드 수
- 연산자 종류별 빈도 (ts_*, rank, group_*, 산술)
- 윈도우 크기 통계 (평균, 최대, 분산)
- 멀티라인 여부, 변수 수
"""

import re
import math
import random
from collections import Counter


class SurrogateModel:
    """
    수식 구조 → Sharpe 예측 경량 모델.
    XGBoost 없이도 동작하도록 Ridge Regression 기반 구현.
    XGBoost가 설치되어 있으면 자동으로 사용.
    """

    def __init__(self, min_samples: int = 30):
        self.min_samples = min_samples
        self.training_data: list[tuple[list[float], float]] = []
        self.model = None
        self._use_xgb = False
        self._weights: list[float] | None = None
        self._bias: float = 0.0
        self._feature_mean: list[float] | None = None
        self._feature_std: list[float] | None = None
        self._trained = False

        # XGBoost 사용 가능 여부 체크
        try:
            import xgboost
            self._use_xgb = True
        except ImportError:
            pass

    @property
    def is_ready(self) -> bool:
        return self._trained and len(self.training_data) >= self.min_samples

    def add_sample(self, expression: str, metrics: dict):
        """평가 완료된 알파를 학습 데이터에 추가"""
        if not metrics:
            return
        sharpe = float(metrics.get("sharpe") or 0)
        features = self._extract_features(expression)
        self.training_data.append((features, sharpe))

        # 일정 간격으로 재학습
        if len(self.training_data) % 50 == 0 and len(self.training_data) >= self.min_samples:
            self._train()

    def predict(self, expression: str) -> float:
        """수식의 예상 Sharpe 반환. 모델 미학습 시 0 반환."""
        if not self.is_ready:
            return 0.0
        features = self._extract_features(expression)
        return self._predict_single(features)

    def filter_candidates(
        self, expressions: list[str], top_ratio: float = 0.5,
    ) -> list[int]:
        """
        후보 수식 리스트에서 상위 top_ratio만 선별.
        적응형: 학습 데이터가 많을수록 더 공격적으로 필터링.
        반환: 선별된 인덱스 리스트.
        """
        if not self.is_ready:
            return list(range(len(expressions)))

        # 적응형 top_ratio: 데이터 많을수록 더 공격적 필터링
        n_samples = len(self.training_data)
        if n_samples >= 200:
            effective_ratio = max(0.35, top_ratio - 0.2)
        elif n_samples >= 100:
            effective_ratio = max(0.40, top_ratio - 0.15)
        elif n_samples >= 50:
            effective_ratio = max(0.50, top_ratio - 0.05)
        else:
            effective_ratio = top_ratio

        scores = [(i, self.predict(expr)) for i, expr in enumerate(expressions)]
        scores.sort(key=lambda x: -x[1])

        n_keep = max(1, int(len(expressions) * effective_ratio))
        selected = [i for i, _ in scores[:n_keep]]

        # 다양성을 위해 하위에서도 10% 랜덤 추가
        remaining = [i for i, _ in scores[n_keep:]]
        n_random = max(1, int(len(remaining) * 0.1))
        if remaining:
            selected.extend(random.sample(remaining, min(n_random, len(remaining))))

        return sorted(selected)

    def _extract_features(self, expression: str) -> list[float]:
        """수식에서 구조적 특징 벡터 추출 (20차원)"""
        features = []

        # 1. 길이 관련
        features.append(len(expression))  # 수식 길이
        features.append(expression.count("("))  # 괄호 깊이 근사

        # 2. 연산자 빈도
        ts_ops = len(re.findall(r'ts_\w+', expression))
        rank_ops = len(re.findall(r'(?:group_)?rank', expression))
        group_ops = len(re.findall(r'group_\w+', expression))
        features.append(ts_ops)
        features.append(rank_ops)
        features.append(group_ops)

        # 3. 산술 연산자
        features.append(expression.count("+"))
        features.append(expression.count("-"))
        features.append(expression.count("*"))
        features.append(expression.count("/"))

        # 4. 윈도우 크기 통계
        windows = [int(w) for w in re.findall(r',\s*(\d+)\)', expression)]
        if windows:
            features.append(sum(windows) / len(windows))  # 평균
            features.append(max(windows))  # 최대
            features.append(min(windows))  # 최소
        else:
            features.extend([0, 0, 0])

        # 5. 필드 다양성
        tokens = set(re.findall(r'[a-z][a-z0-9_]+', expression))
        known_ops = {
            "rank", "group_rank", "group_neutralize", "ts_rank", "ts_delay",
            "ts_delta", "ts_av_diff", "ts_std_dev", "ts_zscore", "ts_mean",
            "ts_sum", "ts_min", "ts_max", "ts_argmin", "ts_argmax",
            "ts_decay_linear", "ts_corr", "ts_covariance", "abs", "log",
            "sign", "power", "max", "min", "sigmoid", "tanh",
        }
        field_count = len(tokens - known_ops)
        features.append(field_count)

        # 6. 멀티라인 여부
        features.append(1.0 if ";" in expression else 0.0)

        # 7. 특정 패턴 존재 여부
        features.append(1.0 if "ts_decay_linear" in expression else 0.0)
        features.append(1.0 if "ts_zscore" in expression else 0.0)
        features.append(1.0 if "ts_corr" in expression else 0.0)
        features.append(1.0 if "group_neutralize" in expression else 0.0)
        features.append(1.0 if "ts_regression" in expression else 0.0)

        return features

    def _train(self):
        """모델 학습"""
        if len(self.training_data) < self.min_samples:
            return

        X = [f for f, _ in self.training_data]
        y = [s for _, s in self.training_data]

        if self._use_xgb:
            self._train_xgb(X, y)
        else:
            self._train_ridge(X, y)

        self._trained = True

    def _train_xgb(self, X: list, y: list):
        """XGBoost 학습"""
        import xgboost as xgb
        import numpy as np

        X_arr = np.array(X, dtype=np.float32)
        y_arr = np.array(y, dtype=np.float32)

        self.model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            verbosity=0,
        )
        self.model.fit(X_arr, y_arr)

    def _train_ridge(self, X: list, y: list):
        """Ridge Regression (XGBoost 없을 때 폴백)"""
        n = len(X)
        dim = len(X[0])

        # 정규화
        self._feature_mean = [0.0] * dim
        self._feature_std = [1.0] * dim

        for j in range(dim):
            vals = [X[i][j] for i in range(n)]
            mean = sum(vals) / n
            var = sum((v - mean) ** 2 for v in vals) / n
            std = math.sqrt(var) if var > 0 else 1.0
            self._feature_mean[j] = mean
            self._feature_std[j] = std

        # 정규화된 X
        X_norm = []
        for i in range(n):
            row = [(X[i][j] - self._feature_mean[j]) / self._feature_std[j]
                   for j in range(dim)]
            X_norm.append(row)

        y_mean = sum(y) / n
        y_centered = [yi - y_mean for yi in y]

        # Ridge: w = (X^T X + λI)^{-1} X^T y
        lam = 1.0
        # X^T X
        XtX = [[0.0] * dim for _ in range(dim)]
        for i in range(n):
            for j in range(dim):
                for k in range(dim):
                    XtX[j][k] += X_norm[i][j] * X_norm[i][k]
        for j in range(dim):
            XtX[j][j] += lam

        # X^T y
        Xty = [0.0] * dim
        for i in range(n):
            for j in range(dim):
                Xty[j] += X_norm[i][j] * y_centered[i]

        # Gauss elimination
        self._weights = self._solve_linear(XtX, Xty)
        self._bias = y_mean

    def _solve_linear(self, A: list, b: list) -> list:
        """가우스 소거법으로 Ax = b 풀기"""
        n = len(b)
        # augmented matrix
        M = [A[i][:] + [b[i]] for i in range(n)]

        for col in range(n):
            # pivot
            max_row = col
            for row in range(col + 1, n):
                if abs(M[row][col]) > abs(M[max_row][col]):
                    max_row = row
            M[col], M[max_row] = M[max_row], M[col]

            if abs(M[col][col]) < 1e-12:
                continue

            for row in range(col + 1, n):
                factor = M[row][col] / M[col][col]
                for j in range(col, n + 1):
                    M[row][j] -= factor * M[col][j]

        # back substitution
        x = [0.0] * n
        for i in range(n - 1, -1, -1):
            if abs(M[i][i]) < 1e-12:
                continue
            x[i] = M[i][n]
            for j in range(i + 1, n):
                x[i] -= M[i][j] * x[j]
            x[i] /= M[i][i]

        return x

    def _predict_single(self, features: list[float]) -> float:
        """단일 예측"""
        if self._use_xgb and self.model is not None:
            import numpy as np
            X = np.array([features], dtype=np.float32)
            return float(self.model.predict(X)[0])
        elif self._weights is not None:
            # Ridge 예측
            dim = len(self._weights)
            norm = [(features[j] - self._feature_mean[j]) / self._feature_std[j]
                    for j in range(dim)]
            pred = self._bias + sum(w * x for w, x in zip(self._weights, norm))
            return pred
        return 0.0

    def get_stats(self) -> dict:
        return {
            "samples": len(self.training_data),
            "trained": self._trained,
            "backend": "xgboost" if self._use_xgb else "ridge",
            "ready": self.is_ready,
        }
