"""
WorldQuant BRAIN IQC 7라운드 알파 자동 탐색기

컨설턴트 기준에 맞춘 실제 BRAIN 제출 기준 적용:
- IS Check: Sharpe, Fitness, Turnover, Returns, Drawdown, Margin, Long/Short Count
- OS Check: Out-of-Sample 성과 검증
- Self-Correlation Check: 기존 알파와의 상관관계 < 0.55
- delay=0 vs delay=1 기준 차등 적용

7라운드 진화 전략:
  R1: 광범위 탐색 (Wide Scan) - 다양한 수식 빠르게 스크리닝
  R2: 패턴 집중 (Pattern Focus) - R1 결과 기반 유망 패턴 집중
  R3: 교배 강화 (Crossover Boost) - 좋은 수식끼리 적극 교배
  R4: 파라미터 최적화 (Param Tuning) - decay/neutralization/truncation 튜닝
  R5: 멀티 리전 확장 (Multi-Region) - 통과 알파를 다른 시장에서 테스트
  R6: 포트폴리오 최적화 (Portfolio Opt) - self-correlation 최소화
  R7: 최종 정제 & 제출 (Final Polish) - 미세 조정 후 제출
"""

import argparse
import random
import time
import traceback

from brain_api import BrainAPI
from evolution import EvolutionEngine
from strategies import StrategySeeds
from alpha_ast import rand_tree
from config import SEARCH_SPACES, ROUND_CONFIGS



def main():
    parser = argparse.ArgumentParser(
        description="WorldQuant BRAIN IQC 7라운드 알파 자동 탐색기",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  # 전체 7라운드 실행 (USA TOP3000)
  python main.py

  # 특정 리전에서 실행
  python main.py --region CHN --universe TOP2000

  # 특정 라운드만 실행
  python main.py --rounds 1,2,3

  # 자동 제출 모드
  python main.py --submit

  # 무한 반복 모드 (틀어놓고 방치)
  python main.py --loop --submit

  # 수식만 미리보기 (API 호출 없이)
  python main.py --dry-run -n 30

  # delay=0으로 탐색 (기준 더 높음)
  python main.py --delay 0

  # 라운드별 개체수 오버라이드
  python main.py --population 300

  # 무한 반복 + 사이클 간 쿨다운 120초
  python main.py --loop --submit --cooldown 120
        """,
    )

    parser.add_argument("--region", default="ALL", help="탐색 리전 (기본: ALL 전체 순회)")
    parser.add_argument("--universe", default="TOP3000", help="유니버스 (기본: TOP3000)")
    parser.add_argument("--delay", type=int, default=1, choices=[0, 1], help="delay (기본: 1)")
    parser.add_argument("--rounds", default=None, help="실행할 라운드 (쉼표 구분, 예: 1,2,3)")
    parser.add_argument("--no-submit", action="store_true", help="자동 제출 비활성화")
    parser.add_argument("--population", type=int, default=None, help="개체수 오버라이드")
    parser.add_argument("--dry-run", action="store_true", help="수식만 생성하여 미리보기")
    parser.add_argument("-n", "--count", type=int, default=30, help="dry-run 시 생성 수")
    parser.add_argument("--seed", type=int, default=None, help="랜덤 시드")
    parser.add_argument("--no-loop", action="store_true", help="1회만 실행 (반복 안 함)")
    parser.add_argument("--cooldown", type=int, default=60, help="반복 사이클 간 대기 시간(초) (기본: 60)")
    parser.add_argument("--no-dashboard", action="store_true", help="대시보드 비활성화")

    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    # ─── Dry-run 모드 ──────────────────────────────────────
    if args.dry_run:
        from alpha_ast import rand_multiline
        strategies = StrategySeeds.all_strategies()
        print(f"📝 생성된 알파 수식 ({args.count}개):\n")
        for i in range(args.count):
            r = random.random()
            if r < 0.15:
                # 멀티라인
                tree = rand_multiline(max_depth=5)
                expr = tree.to_regular()
                print(f"  {i+1:3d}. [MULTILINE] {expr[:80]}...")
            elif r < 0.55:
                tree = random.choice(strategies)()
                expr = tree.to_regular() if tree.is_multiline else tree.to_expr()
                print(f"  {i+1:3d}. {expr}")
            else:
                tree = rand_tree(max_depth=4)
                print(f"  {i+1:3d}. {tree.to_expr()}")
        return

    # ─── 개체수 오버라이드 ─────────────────────────────────
    if args.population:
        for cfg in ROUND_CONFIGS.values():
            cfg["population_size"] = args.population

    # ─── 라운드 파싱 ───────────────────────────────────────
    round_nums = None
    if args.rounds:
        round_nums = [int(r.strip()) for r in args.rounds.split(",")]

    # ─── 대시보드 ────────────────────────────────────────
    if not args.no_dashboard:
        import threading
        from dashboard import DashboardHandler
        from http.server import HTTPServer
        def _run_dashboard():
            import socket
            port = 8050
            for p in [8050, 8051, 8052, 8053]:
                try:
                    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    s.bind(("0.0.0.0", p))
                    s.close()
                    port = p
                    break
                except OSError:
                    continue
            try:
                server = HTTPServer(("0.0.0.0", port), DashboardHandler)
                print(f"📊 대시보드: http://localhost:{port}")
                server.serve_forever()
            except OSError:
                print("⚠️  대시보드 포트 사용 불가 (무시)")
        t = threading.Thread(target=_run_dashboard, daemon=True)
        t.start()

    # ─── API 연결 ──────────────────────────────────────────
    print("🔗 BRAIN 플랫폼 연결 중...")
    api = BrainAPI()

    # ─── 탐색 공간 결정 ────────────────────────────────────
    if args.region.upper() == "ALL":
        # priority 순 정렬 → 전체 리전 자동 순회
        all_spaces = sorted(SEARCH_SPACES, key=lambda s: s["priority"])
        multi_region = True
    else:
        all_spaces = [{"region": args.region, "universe": args.universe, "delay": args.delay}]
        multi_region = False

    # ─── 진화 엔진 실행 ────────────────────────────────────
    engine = EvolutionEngine(api)

    cycle = 0
    total_passed = 0
    total_submitted = 0

    while True:
        cycle += 1

        for space_idx, space in enumerate(all_spaces):
            region_tag = f"{space['region']}/{space['universe']}/d{space['delay']}"

            if not args.no_loop or multi_region:
                print(f"\n\n{'#'*65}")
                if multi_region:
                    print(f"♻️  사이클 {cycle} — 리전 {space_idx+1}/{len(all_spaces)}: {region_tag}")
                else:
                    print(f"♻️  사이클 {cycle} 시작")
                print(f"   누적 제출: {total_submitted}개 | 누적 통과: {total_passed}개")
                print(f"{'#'*65}")

            try:
                passed = engine.run_all_rounds(
                    search_space=space,
                    auto_submit=not args.no_submit,
                    rounds=round_nums,
                )
            except KeyboardInterrupt:
                raise
            except Exception as e:
                print(f"\n⚠️  사이클 {cycle} [{region_tag}] 에러: {e}")
                traceback.print_exc()
                if args.no_loop and not multi_region:
                    raise

                # 세션 재연결 시도
                print(f"   60초 후 재시도...")
                try:
                    time.sleep(60)
                except KeyboardInterrupt:
                    print(f"\n🛑 사용자 중단!")
                    print(f"   총 {cycle}사이클 | 통과 {total_passed}개 | 제출 {total_submitted}개")
                    return
                try:
                    api._ensure_session()
                    print("   ✅ 세션 재연결 성공")
                except Exception:
                    print("   🔄 세션 재연결 실패, 새 세션 시작...")
                    try:
                        api = BrainAPI()
                        engine.api = api
                    except Exception as e2:
                        print(f"   ❌ 재연결 실패: {e2}, 120초 후 재시도")
                        time.sleep(120)

                # 크래시 복구: 같은 리전에서 남은 라운드 재시도
                remaining_rounds = None
                if hasattr(engine, 'round_history') and engine.round_history:
                    last_completed = max(
                        (h.get("round", 0) for h in engine.round_history),
                        default=0,
                    )
                    all_rounds = round_nums or list(range(1, 8))
                    remaining_rounds = [r for r in all_rounds if r > last_completed]

                if remaining_rounds:
                    print(f"   🔄 남은 라운드 {remaining_rounds} 재시도 [{region_tag}]")
                    engine.reset_for_next_cycle()
                    try:
                        passed = engine.run_all_rounds(
                            search_space=space,
                            auto_submit=not args.no_submit,
                            rounds=remaining_rounds,
                        )
                    except KeyboardInterrupt:
                        raise
                    except Exception as e2:
                        print(f"   ❌ 재시도도 실패: {e2}, 다음 리전으로...")
                        engine.reset_for_next_cycle()
                        continue
                else:
                    engine.reset_for_next_cycle()
                    continue

            cycle_passed = len(passed) if passed else 0
            total_passed += cycle_passed
            total_submitted = engine.total_submitted_count

            # ─── 리전 결과 ──────────────────────────────────
            if passed:
                print(f"\n🎉 [{region_tag}]: {cycle_passed}개 알파가 제출 기준 통과!")
                if args.no_submit:
                    print(f"   --submit 옵션으로 자동 제출할 수 있습니다.")
            else:
                print(f"\n💡 [{region_tag}]: 이번에 통과한 알파 없음")

            # 엔진 리셋 (다음 리전 준비, 명예의 전당과 제출 기록은 유지)
            engine.reset_for_next_cycle()

        # 무한 반복이 아니면 1회만 실행
        if args.no_loop:
            break

        # 다음 사이클 준비
        print(f"\n⏳ {args.cooldown}초 대기 후 사이클 {cycle+1} 시작...")
        print(f"   (Ctrl+C로 중단)")
        try:
            time.sleep(args.cooldown)
        except KeyboardInterrupt:
            print(f"\n\n🛑 사용자 중단!")
            print(f"   총 {cycle}사이클 완료 | 통과 {total_passed}개 | 제출 {total_submitted}개")
            break



if __name__ == "__main__":
    main()
