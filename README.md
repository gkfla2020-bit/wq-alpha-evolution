# WQ Alpha Evolution

Automated alpha discovery engine for [WorldQuant BRAIN](https://www.worldquantbrain.com/) platform. Uses genetic programming with advanced evolutionary algorithms to generate, evaluate, and submit alpha expressions.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    7-Round Evolution                     │
│  R1 Wide Scan → R2 Pattern → R3 Crossover → R4 Tuning  │
│  R5 Multi-Region → R6 Portfolio Opt → R7 Final Polish   │
└────────────────────────┬────────────────────────────────┘
                         │
    ┌────────────────────┼────────────────────┐
    ▼                    ▼                    ▼
┌─────────┐      ┌─────────────┐      ┌───────────┐
│ Island   │      │  MAP-Elites │      │ Surrogate │
│ Model    │◄────►│  Archive    │      │ Model     │
│ (4 pops) │      │ (behavior)  │      │ (filter)  │
└─────────┘      └─────────────┘      └───────────┘
    │                    │                    │
    ▼                    ▼                    ▼
┌─────────────────────────────────────────────────────────┐
│              BRAIN API (ACE API Gold)                    │
│         Batch Simulation → IS Check → Submit            │
└─────────────────────────────────────────────────────────┘
```

## Key Features

- **Island Model**: 4 independent populations with periodic migration
- **ε-Lexicase Selection**: Multi-objective parent selection optimized for GP
- **SHADE**: Success-History Adaptive Differential Evolution for F/CR tuning
- **MAP-Elites**: Behavioral diversity archive (Sharpe × Turnover grid)
- **Surrogate Model**: TF-IDF based pre-filter to skip low-potential expressions
- **Pattern Learner**: Learns successful field/operator patterns from Hall of Fame
- **Field Explorer**: Discovers underexplored BRAIN data fields
- **Adaptive Operator Selection**: UCB1-based operator probability adjustment
- **Self-Correlation Aware**: Penalizes high self-corr expressions to find novel alphas
- **Atomic Checkpoints**: Crash-safe checkpoint saves with temp file + os.replace
- **Multi-Region**: Auto-cycles through USA, EUR, CHN, ASI, IND, AMR, GLB
- **Live Dashboard**: Real-time monitoring at http://localhost:8050

## Prerequisites

- Python 3.10+
- WorldQuant BRAIN account
- **ACE API [Gold]** library (not included — obtain from WorldQuant BRAIN consultant program)

## Setup

```bash
# Clone
git clone https://github.com/gkfla2020-bit/wq-alpha-evolution.git
cd wq-alpha-evolution

# Virtual environment
python -m venv venv
source venv/bin/activate

# Dependencies
pip install -r requirements.txt

# ACE API library (place in project root)
# Copy your "ACE API [Gold]" folder here:
#   wq-alpha-evolution/
#   ├── ACE API [Gold]/
#   │   ├── ace_lib.py
#   │   ├── helpful_functions.py
#   │   └── ...
#   ├── main.py
#   └── ...

# Configure credentials
# Edit config.py and fill in BRAIN_CREDENTIALS:
#   BRAIN_CREDENTIALS = {
#       "email": "your_email@example.com",
#       "password": "your_password",
#   }
```

## Usage

```bash
# Full 7-round evolution (all regions, auto-submit, infinite loop)
python main.py

# Specific region
python main.py --region USA --universe TOP3000

# Specific rounds only
python main.py --rounds 1,2,3

# Disable auto-submit (evaluate only)
python main.py --no-submit

# Single cycle (no loop)
python main.py --no-loop

# Dry run (generate expressions without API calls)
python main.py --dry-run -n 50

# delay=0 mode (stricter criteria)
python main.py --delay 0

# Override population size
python main.py --population 300

# Custom cooldown between cycles
python main.py --cooldown 120

# macOS: keep alive + log
caffeinate -ds python -u main.py 2>&1 | tee run.log
```

## 7-Round Strategy

| Round | Name | Pop | Gen | Focus |
|-------|------|-----|-----|-------|
| R1 | Wide Scan | 200 | 5 | Broad random + template exploration |
| R2 | Pattern Focus | 150 | 8 | Concentrate on promising patterns from R1 |
| R3 | Crossover Boost | 120 | 10 | Aggressive crossover between good expressions |
| R4 | Param Tuning | 60 | 5 | Optimize decay/neutralization/truncation |
| R5 | Multi-Region | 80 | 6 | Test passing alphas across different markets |
| R6 | Portfolio Opt | 100 | 8 | Minimize self-correlation for portfolio diversity |
| R7 | Final Polish | 50 | 12 | Fine-tune top alphas and submit |

## Supported Regions

| Region | Universes |
|--------|-----------|
| USA | TOP3000, TOP1000, TOP500, TOP200, ILLIQUID_MINVOL1M, TOPSP500 |
| EUR | TOP2500, TOP1200, TOP800, TOP400, ILLIQUID_MINVOL1M, TOPCS1600 |
| GLB | TOP3000, MINVOL1M, TOPDIV3000 |
| CHN | TOP2000 |
| ASI | MINVOL1M, ILLIQUID_MINVOL1M |
| AMR | TOP600 |
| IND | TOP500 |

## Project Structure

```
wq-alpha-evolution/
├── main.py              # Entry point, CLI, cycle management
├── evolution.py         # Core evolution engine (Island, SHADE, MAP-Elites)
├── alpha_ast.py         # AST for alpha expressions (tree generation, mutation, crossover)
├── brain_api.py         # BRAIN API client (ACE API Gold wrapper)
├── evaluator.py         # Alpha evaluation (IS check, IQC scoring, MDL penalty)
├── config.py            # All configuration (credentials, regions, round params)
├── strategies.py        # Template-based seed strategies
├── pattern_learner.py   # Learns patterns from successful alphas
├── surrogate.py         # TF-IDF surrogate model for pre-filtering
├── field_explorer.py    # BRAIN data field discovery
├── dashboard.py         # Live web dashboard (port 8050)
├── run.sh               # macOS launch script
└── requirements.txt
```

## Output

Results are saved to `results/` directory:
- `evolution_YYYYMMDD_HHMMSS.json` — Full run results (Hall of Fame, MAP-Elites, operator stats)
- `checkpoint_latest.json` — Crash recovery checkpoint (auto-saved every round)

## Notes

- The program requires biometric authentication on first launch (BRAIN Persona verification)
- Batch simulation uses concurrent=5, multi=5 for optimal throughput
- BRAIN has a hard limit of 64 operators per expression
- Hall of Fame stores up to 100 alphas with structural deduplication
- Self-correlation > 0.55 blocks Hall of Fame entry and penalizes IQC score by up to 80%

## License

MIT
