"""
WorldQuant BRAIN IQC 대회 + 컨설턴트 프로그램 설정
실제 BRAIN 플랫폼 제출 기준 반영
"""

# ============================================================
# 인증 설정
# BRAIN 플랫폼 계정 정보를 입력하세요
# ============================================================
API_KEY = ""  # API 키가 있으면 여기에 입력

BRAIN_CREDENTIALS = {
    "email": "",       # BRAIN 계정 이메일
    "password": "",    # BRAIN 계정 비밀번호
}

BASE_URL = "https://api.worldquantbrain.com"

# ============================================================
# BRAIN 플랫폼 실제 알파 제출 기준 (IS Check)
# delay=1과 delay=0의 기준이 다름
# ============================================================
SUBMISSION_CRITERIA = {
    "delay_1": {
        "min_sharpe": 0.58,
        "min_fitness": 1.0,
        "max_turnover": 0.70,
        "min_returns": 0.0,
        "max_drawdown": -0.50,
        "min_margin": 0.0003,
        "min_long_count": 50,
        "min_short_count": 50,
    },
    "delay_0": {
        "min_sharpe": 1.25,
        "min_fitness": 1.5,
        "max_turnover": 0.70,
        "min_returns": 0.0,
        "max_drawdown": -0.50,
        "min_margin": 0.0003,
        "min_long_count": 50,
        "min_short_count": 50,
    },
}

# self-correlation 기준
MAX_SELF_CORRELATION = 0.55

# ============================================================
# IQC 점수 최적화 기준
# ============================================================
IQC_TARGET = {
    "target_sharpe": 1.5,
    "target_fitness": 1.5,
    "target_turnover": 0.30,
    "target_returns": 0.05,
    "target_drawdown": -0.05,
}

# ============================================================
# 탐색 공간: region/universe/delay 조합
# 실제 BRAIN 플랫폼에서 지원하는 조합만 사용
# ─ USA: TOP3000/TOP1000/TOP500/TOP200/ILLIQUID_MINVOL1M/TOPSP500
# ─ GLB: TOP3000/MINVOL1M/TOPDIV3000
# ─ EUR: TOP2500/TOP1200/TOP800/TOP400/ILLIQUID_MINVOL1M/TOPCS1600
# ─ ASI: MINVOL1M/ILLIQUID_MINVOL1M
# ─ CHN: TOP2000
# ─ AMR: TOP600
# ─ IND: TOP500
# ============================================================
SEARCH_SPACES = [
    {"region": "USA", "universe": "TOP3000", "delay": 1, "priority": 1},
    {"region": "USA", "universe": "TOP1000", "delay": 1, "priority": 2},
    {"region": "USA", "universe": "TOP500", "delay": 1, "priority": 2},
    {"region": "EUR", "universe": "TOP1200", "delay": 1, "priority": 1},
    {"region": "EUR", "universe": "TOP800", "delay": 1, "priority": 2},
    {"region": "CHN", "universe": "TOP2000", "delay": 1, "priority": 1},
    {"region": "ASI", "universe": "MINVOL1M", "delay": 1, "priority": 2},
    {"region": "IND", "universe": "TOP500", "delay": 1, "priority": 2},
    {"region": "AMR", "universe": "TOP600", "delay": 1, "priority": 2},
    {"region": "GLB", "universe": "TOP3000", "delay": 1, "priority": 3},
    {"region": "USA", "universe": "TOP3000", "delay": 0, "priority": 3},
]

# ============================================================
# 시뮬레이션 기본 설정
# ============================================================
SIMULATION_BASE = {
    "instrumentType": "EQUITY",
    "dataType": "EQUITY",
    "language": "FASTEXPR",
    "pasteurization": "ON",
    "unitHandling": "VERIFY",
    "nanHandling": "OFF",
}

SIMULATION_REGULAR = {
    "instrumentType": "EQUITY",
    "dataType": "EQUITY",
    "language": "REGULAR",
    "pasteurization": "ON",
    "unitHandling": "VERIFY",
    "nanHandling": "OFF",
}

# ============================================================
# 리전별 특화 설정
# ============================================================
REGION_CONFIGS = {
    "USA": {"preferred_neutralization": "SUBINDUSTRY", "preferred_fields": "all"},
    "CHN": {"preferred_neutralization": "INDUSTRY", "preferred_fields": "asia"},
    "ASI": {"preferred_neutralization": "INDUSTRY", "preferred_fields": "asia"},
    "IND": {"preferred_neutralization": "INDUSTRY", "preferred_fields": "asia"},
    "AMR": {"preferred_neutralization": "INDUSTRY", "preferred_fields": "all"},
    "EUR": {"preferred_neutralization": "INDUSTRY", "preferred_fields": "all"},
    "GLB": {"preferred_neutralization": "MARKET", "preferred_fields": "all"},
}

DELAY0_OVERRIDES = {
    "preferred_decay": [0, 1, 2],
    "preferred_truncation": [0.01, 0.03, 0.05],
    "preferred_neutralization": ["SUBINDUSTRY", "INDUSTRY"],
}

# ============================================================
# 동적 파라미터 탐색 범위
# ============================================================
PARAM_RANGES = {
    "decay": [0, 2, 4, 6, 8, 10, 12, 15],
    "truncation": [0.01, 0.03, 0.05, 0.08, 0.10],
    "neutralization": ["SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET", "NONE"],
}

# ============================================================
# 7라운드 진화 설정
# ============================================================
ROUND_CONFIGS = {
    1: {
        "name": "Wide Scan",
        "population_size": 200,
        "generations": 5,
        "elite_ratio": 0.05,
        "mutation_rate": 0.5,
        "crossover_rate": 0.3,
        "tournament_size": 3,
        "max_depth": 3,
        "strategy_mix": {"random": 0.6, "template": 0.4},
        "param_search": False,
    },
    2: {
        "name": "Pattern Focus",
        "population_size": 150,
        "generations": 8,
        "elite_ratio": 0.10,
        "mutation_rate": 0.4,
        "crossover_rate": 0.5,
        "tournament_size": 5,
        "max_depth": 4,
        "strategy_mix": {"evolved": 0.5, "template": 0.3, "random": 0.2},
        "param_search": False,
    },
    3: {
        "name": "Crossover Boost",
        "population_size": 120,
        "generations": 10,
        "elite_ratio": 0.15,
        "mutation_rate": 0.25,
        "crossover_rate": 0.7,
        "tournament_size": 7,
        "max_depth": 5,
        "strategy_mix": {"evolved": 0.7, "template": 0.2, "random": 0.1},
        "param_search": False,
    },
    4: {
        "name": "Param Tuning",
        "population_size": 60,
        "generations": 5,
        "elite_ratio": 0.20,
        "mutation_rate": 0.15,
        "crossover_rate": 0.4,
        "tournament_size": 5,
        "max_depth": 5,
        "strategy_mix": {"evolved": 0.9, "random": 0.1},
        "param_search": True,
    },
    5: {
        "name": "Multi-Region",
        "population_size": 80,
        "generations": 6,
        "elite_ratio": 0.15,
        "mutation_rate": 0.3,
        "crossover_rate": 0.5,
        "tournament_size": 5,
        "max_depth": 5,
        "strategy_mix": {"evolved": 0.6, "cross_region": 0.3, "random": 0.1},
        "param_search": True,
    },
    6: {
        "name": "Portfolio Opt",
        "population_size": 100,
        "generations": 8,
        "elite_ratio": 0.10,
        "mutation_rate": 0.4,
        "crossover_rate": 0.5,
        "tournament_size": 5,
        "max_depth": 5,
        "strategy_mix": {"evolved": 0.5, "decorrelation": 0.3, "random": 0.2},
        "param_search": True,
    },
    7: {
        "name": "Final Polish",
        "population_size": 50,
        "generations": 12,
        "elite_ratio": 0.25,
        "mutation_rate": 0.10,
        "crossover_rate": 0.3,
        "tournament_size": 3,
        "max_depth": 6,
        "strategy_mix": {"evolved": 0.95, "random": 0.05},
        "param_search": True,
    },
}

# ============================================================
# 컨설턴트 프로그램 포인트 시스템
# ============================================================
CONSULTANT_TIERS = {
    "bronze": {"min_points": 0, "label": "Bronze"},
    "silver": {"min_points": 2000, "label": "Silver"},
    "gold": {"min_points": 10000, "label": "Gold"},
}
