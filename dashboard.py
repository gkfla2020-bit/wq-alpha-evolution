"""
WQ Alpha Evolution Dashboard v2

실시간 모니터링: 프로세스 상태, 최근 로그, 세대별 진행률,
리전별 현황, MAP-Elites, Hall of Fame, Near Misses.

사용법:
  python dashboard.py              # 기본 포트 8050
  python dashboard.py --port 9090  # 커스텀 포트
"""

import json
import os
import glob
import subprocess
import argparse
from http.server import HTTPServer, SimpleHTTPRequestHandler
from datetime import datetime


def load_latest_data(results_dir: str = "results") -> dict:
    """최신 결과 데이터 로드"""
    data = {
        "hall_of_fame": [],
        "submitted_alphas": [],
        "near_misses": [],
        "map_elites": {"coverage": 0, "size": 0, "cells": {}},
        "operator_stats": {},
        "round_history": [],
        "timestamp": "",
        "total_simulations": 0,
    }

    checkpoint = os.path.join(results_dir, "checkpoint_latest.json")
    if os.path.exists(checkpoint):
        try:
            with open(checkpoint, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            pass

    files = sorted(glob.glob(os.path.join(results_dir, "evolution_*.json")))
    for filepath in files:
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                fdata = json.load(f)
            existing_exprs = {a.get("expression") for a in data.get("submitted_alphas", [])}
            for alpha in fdata.get("submitted_alphas", []):
                if alpha.get("expression") not in existing_exprs:
                    data.setdefault("submitted_alphas", []).append(alpha)
        except Exception:
            continue

    return data


def get_process_status() -> dict:
    """main.py 프로세스 상태 확인"""
    try:
        result = subprocess.run(
            ["ps", "aux"], capture_output=True, text=True, timeout=5
        )
        lines = [l for l in result.stdout.split("\n") if "main.py" in l and "grep" not in l]
        running = [l for l in lines if " S" in l or " R" in l]
        stopped = [l for l in lines if " T" in l]
        return {
            "running": len(running),
            "stopped": len(stopped),
            "total": len(lines),
            "status": "RUNNING" if running else ("STOPPED" if stopped else "OFF"),
        }
    except Exception:
        return {"running": 0, "stopped": 0, "total": 0, "status": "UNKNOWN"}


def get_recent_logs(log_path: str = "run.log", lines: int = 30) -> list:
    """최근 로그 라인 읽기"""
    if not os.path.exists(log_path):
        return ["(run.log 파일 없음)"]
    try:
        result = subprocess.run(
            ["tail", f"-{lines}", log_path],
            capture_output=True, text=True, timeout=5
        )
        return result.stdout.strip().split("\n") if result.stdout.strip() else ["(로그 비어있음)"]
    except Exception:
        return ["(로그 읽기 실패)"]



def generate_html(data: dict) -> str:
    """대시보드 HTML 생성"""
    hof = data.get("hall_of_fame", [])
    submitted = data.get("submitted_alphas", [])
    near_misses = data.get("near_misses", [])
    map_elites = data.get("map_elites", {})
    op_stats = data.get("operator_stats", {})
    round_history = data.get("round_history", [])
    timestamp = data.get("timestamp", "N/A")

    total_hof = len(hof)
    total_submitted = len(submitted)
    total_near = len(near_misses)
    total_sims = data.get("total_simulations", 0)
    map_coverage = map_elites.get("coverage", 0)
    map_size = map_elites.get("size", 0)

    best_score = max((h.get("iqc_score", 0) for h in hof), default=0)
    best_sharpe = max((h.get("metrics", {}).get("sharpe", 0) for h in hof), default=0)
    avg_score = sum(h.get("iqc_score", 0) for h in hof) / max(1, total_hof)

    proc = get_process_status()
    status_color = {"RUNNING": "#00e676", "STOPPED": "#ff5252", "OFF": "#666", "UNKNOWN": "#ffab00"}
    status_icon = {"RUNNING": "●", "STOPPED": "■", "OFF": "○", "UNKNOWN": "?"}

    logs = get_recent_logs()
    log_html = "\n".join(
        f'<div class="log-line{"" if "❌" not in l else " log-fail"}'
        f'{"" if "🔸" not in l else " log-near"}'
        f'{"" if "✅" not in l else " log-pass"}'
        f'{"" if "🎉" not in l else " log-pass"}'
        f'>{l}</div>'
        for l in logs
    )

    sorted_ops = sorted(op_stats.items(), key=lambda x: -x[1])
    max_op_val = max((v for _, v in sorted_ops), default=0.01)

    # Round history rows
    round_rows = ""
    for rh in round_history:
        round_rows += f"""<tr>
            <td>R{rh.get('round', '?')}</td>
            <td>{rh.get('name', '')}</td>
            <td>{rh.get('hall_of_fame_count', 0)}</td>
            <td>{rh.get('submitted_count', 0)}</td>
            <td>{rh.get('best_score', 0):.2f}</td>
            <td>{rh.get('map_elites_coverage', 0):.1%}</td>
        </tr>"""

    # Hall of Fame rows
    hof_rows = ""
    for i, h in enumerate(sorted(hof, key=lambda x: -x.get("iqc_score", 0))[:20]):
        m = h.get("metrics", {})
        full_expr = h.get("expression", "").replace('"', '&quot;').replace('<', '&lt;').replace('>', '&gt;')
        short_expr = full_expr[:55]
        hof_rows += f"""<tr>
            <td>{i+1}</td>
            <td class="expr-cell" onclick="this.classList.toggle('expanded')" title="클릭하면 전체 수식">{full_expr}</td>
            <td class="num">{h.get('iqc_score', 0):.2f}</td>
            <td class="num">{m.get('sharpe', 0):.3f}</td>
            <td class="num">{m.get('fitness', 0):.3f}</td>
            <td class="num">{m.get('turnover', 0):.3f}</td>
            <td>{'✅' if h.get('submitted') else ''}</td>
        </tr>"""

    # MAP-Elites full expression rows
    map_cells = map_elites.get("cells", {})
    map_rows = ""
    sorted_cells = sorted(map_cells.items(), key=lambda x: -x[1].get("iqc_score", 0))
    for i, (key, cell) in enumerate(sorted_cells):
        m = cell.get("metrics", {})
        full_expr = cell.get("expression", "").replace('"', '&quot;').replace('<', '&lt;').replace('>', '&gt;')
        sharpe = float(m.get("sharpe", 0) or 0)
        fitness = float(m.get("fitness", 0) or 0)
        turnover = float(m.get("turnover", 0) or 0)
        map_rows += f"""<tr>
            <td>{i+1}</td>
            <td class="expr-cell" onclick="this.classList.toggle('expanded')" title="클릭하면 전체 수식">{full_expr}</td>
            <td class="num">{cell.get('iqc_score', 0):.2f}</td>
            <td class="num">{sharpe:.3f}</td>
            <td class="num">{fitness:.3f}</td>
            <td class="num">{turnover:.3f}</td>
        </tr>"""

    # Near Misses rows
    near_rows = ""
    for i, h in enumerate(sorted(near_misses, key=lambda x: -x.get("iqc_score", 0))[:20]):
        m = h.get("metrics", {})
        full_expr = h.get("expression", "").replace('"', '&quot;').replace('<', '&lt;').replace('>', '&gt;')
        sharpe = m.get("sharpe", 0) or 0
        fitness = m.get("fitness", 0) or 0
        turnover = m.get("turnover", 0) or 0
        reasons = h.get("failure_reasons", [])
        if not reasons:
            reasons = []
            if sharpe < 0.58: reasons.append("LOW_SHARPE")
            if fitness < 1.0: reasons.append("LOW_FIT")
            if turnover > 0.70: reasons.append("HIGH_TO")
        reason_str = ", ".join(reasons[:2]) if reasons else "CHECKS"
        near_rows += f"""<tr>
            <td>{i+1}</td>
            <td class="expr-cell" onclick="this.classList.toggle('expanded')" title="클릭하면 전체 수식">{full_expr}</td>
            <td class="num">{h.get('iqc_score', 0):.2f}</td>
            <td class="num">{sharpe:.3f}</td>
            <td class="num">{fitness:.3f}</td>
            <td class="reason">{reason_str}</td>
        </tr>"""

    # Operator bars
    op_bars = ""
    for op, val in sorted_ops[:15]:
        pct = val / max(0.01, max_op_val) * 100
        op_bars += f"""<div class="op-row">
            <span class="op-name">{op}</span>
            <div class="op-track"><div class="op-fill" style="width:{pct:.0f}%"></div></div>
            <span class="op-val">{val:.3f}</span>
        </div>"""

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta http-equiv="refresh" content="15">
<title>WQ Alpha Dashboard</title>
<style>
:root {{
    --bg: #0c0c10;
    --card: #14141a;
    --border: #1e1e28;
    --text: #c8c8d0;
    --dim: #555;
    --accent: #00e676;
    --warn: #ffab00;
    --fail: #ff5252;
    --blue: #448aff;
}}
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family: -apple-system, 'SF Pro Text', 'Helvetica Neue', sans-serif; background: var(--bg); color: var(--text); }}
.container {{ max-width: 1400px; margin: 0 auto; padding: 20px; }}

/* Header */
.header {{ display: flex; justify-content: space-between; align-items: center; padding: 16px 0; border-bottom: 1px solid var(--border); margin-bottom: 20px; }}
.header h1 {{ font-size: 1.1rem; font-weight: 600; color: var(--accent); letter-spacing: 1px; }}
.header-right {{ display: flex; align-items: center; gap: 16px; }}
.status-badge {{ display: flex; align-items: center; gap: 6px; font-size: .75rem; padding: 4px 12px; border-radius: 20px; background: rgba(255,255,255,.04); border: 1px solid var(--border); }}
.status-dot {{ font-size: .6rem; }}
.header-time {{ font-size: .7rem; color: var(--dim); }}

/* Cards Grid */
.cards {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; margin-bottom: 20px; }}
.card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }}
.card-val {{ font-size: 1.8rem; font-weight: 700; line-height: 1; margin-bottom: 4px; }}
.card-label {{ font-size: .65rem; color: var(--dim); text-transform: uppercase; letter-spacing: .8px; }}

/* Two Column Layout */
.two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 20px; }}

/* Section */
.section {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 16px; }}
.section-title {{ font-size: .75rem; font-weight: 600; color: var(--accent); text-transform: uppercase; letter-spacing: 1px; margin-bottom: 12px; padding-bottom: 8px; border-bottom: 1px solid var(--border); }}
.section-title.warn {{ color: var(--warn); }}
.section-title.blue {{ color: var(--blue); }}

/* Log */
.log-box {{ background: #0a0a0e; border-radius: 6px; padding: 12px; max-height: 320px; overflow-y: auto; font-family: 'SF Mono', 'Fira Code', monospace; font-size: .7rem; line-height: 1.6; }}
.log-line {{ white-space: pre-wrap; word-break: break-all; color: #888; }}
.log-fail {{ color: #ff5252; }}
.log-near {{ color: #ffab00; }}
.log-pass {{ color: #00e676; }}

/* Table */
table {{ width: 100%; border-collapse: collapse; font-size: .72rem; }}
th {{ text-align: left; padding: 6px 8px; color: var(--dim); font-weight: 500; font-size: .65rem; text-transform: uppercase; letter-spacing: .5px; border-bottom: 1px solid var(--border); }}
td {{ padding: 5px 8px; border-bottom: 1px solid rgba(255,255,255,.03); }}
tr:hover {{ background: rgba(255,255,255,.02); }}
.expr {{ font-family: 'SF Mono', monospace; font-size: .65rem; color: #aaa; max-width: 300px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
.expr-cell {{ font-family: 'SF Mono', monospace; font-size: .65rem; color: #aaa; max-width: 400px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; cursor: pointer; }}
.expr-cell.expanded {{ white-space: pre-wrap; word-break: break-all; max-width: none; color: #ddd; background: rgba(255,255,255,.03); padding: 6px; border-radius: 4px; }}
.expr-cell:hover {{ color: var(--accent); }}
.num {{ font-family: 'SF Mono', monospace; text-align: right; }}
.reason {{ color: var(--fail); font-size: .65rem; }}

/* Operator Bars */
.op-row {{ display: flex; align-items: center; gap: 8px; margin-bottom: 6px; }}
.op-name {{ width: 140px; font-size: .7rem; color: #aaa; text-align: right; flex-shrink: 0; }}
.op-track {{ flex: 1; height: 14px; background: rgba(255,255,255,.04); border-radius: 3px; overflow: hidden; }}
.op-fill {{ height: 100%; background: linear-gradient(90deg, var(--accent), #00aa55); border-radius: 3px; transition: width .3s; }}
.op-val {{ width: 50px; font-family: 'SF Mono', monospace; font-size: .65rem; color: var(--dim); }}

/* Empty State */
.empty {{ color: var(--dim); font-size: .75rem; text-align: center; padding: 20px; }}

/* Footer */
.footer {{ text-align: center; padding: 16px; color: #333; font-size: .65rem; }}

@media (max-width: 900px) {{
    .cards {{ grid-template-columns: repeat(3, 1fr); }}
    .two-col {{ grid-template-columns: 1fr; }}
}}
</style>
</head>
<body>
<div class="container">

<div class="header">
    <h1>WQ Alpha Evolution</h1>
    <div class="header-right">
        <div class="status-badge">
            <span class="status-dot" style="color:{status_color.get(proc['status'], '#666')}">{status_icon.get(proc['status'], '?')}</span>
            <span>{proc['status']}</span>
            <span style="color:var(--dim)">({proc['running']} proc)</span>
        </div>
        <span class="header-time">{now}</span>
    </div>
</div>

<div class="cards">
    <div class="card">
        <div class="card-val" style="color:var(--accent)">{total_submitted}</div>
        <div class="card-label">Submitted</div>
    </div>
    <div class="card">
        <div class="card-val" style="color:var(--blue)">{total_hof}</div>
        <div class="card-label">Hall of Fame</div>
    </div>
    <div class="card">
        <div class="card-val" style="color:var(--warn)">{total_near}</div>
        <div class="card-label">Near Misses</div>
    </div>
    <div class="card">
        <div class="card-val">{best_sharpe:.2f}</div>
        <div class="card-label">Best Sharpe</div>
    </div>
    <div class="card">
        <div class="card-val">{map_coverage:.0%}</div>
        <div class="card-label">MAP Coverage</div>
    </div>
    <div class="card">
        <div class="card-val">{total_sims:,}</div>
        <div class="card-label">Total Sims</div>
    </div>
</div>

<div class="section">
    <div class="section-title blue">Live Log (run.log)</div>
    <div class="log-box">{log_html}</div>
</div>

<div class="two-col">
    <div class="section">
        <div class="section-title">Round History</div>
        {f'<table><tr><th>R</th><th>Name</th><th>HoF</th><th>Sub</th><th>Best</th><th>MAP</th></tr>{round_rows}</table>' if round_rows else '<div class="empty">아직 완료된 라운드 없음</div>'}
    </div>
    <div class="section">
        <div class="section-title">Operator Performance</div>
        {op_bars if op_bars else '<div class="empty">데이터 수집 중</div>'}
    </div>
</div>

<div class="section">
    <div class="section-title">Hall of Fame (Top 20)</div>
    {f'<table><tr><th>#</th><th>Expression</th><th>Score</th><th>Sharpe</th><th>Fitness</th><th>TO</th><th>Sub</th></tr>{hof_rows}</table>' if hof_rows else '<div class="empty">아직 Hall of Fame 없음</div>'}
</div>

<div class="section">
    <div class="section-title warn">Near Misses (Top 20)</div>
    {f'<table><tr><th>#</th><th>Expression</th><th>Score</th><th>Sharpe</th><th>Fitness</th><th>Reason</th></tr>{near_rows}</table>' if near_rows else '<div class="empty">아직 Near Miss 없음</div>'}
</div>

<div class="section">
    <div class="section-title blue">MAP-Elites Archive ({map_size}개 — 클릭하면 전체 수식)</div>
    {f'<table><tr><th>#</th><th>Expression</th><th>Score</th><th>Sharpe</th><th>Fitness</th><th>TO</th></tr>{map_rows}</table>' if map_rows else '<div class="empty">아직 MAP-Elites 비어있음</div>'}
</div>

<div class="footer">WQ Alpha Evolution v4 Dashboard — auto-refresh 15s</div>

</div>
</body>
</html>"""
    return html


class DashboardHandler(SimpleHTTPRequestHandler):
    """대시보드 HTTP 핸들러"""

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            data = load_latest_data()
            html = generate_html(data)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.end_headers()
            self.wfile.write(html.encode("utf-8"))
        elif self.path == "/api/data":
            data = load_latest_data()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False, default=str).encode("utf-8"))
        elif self.path == "/api/logs":
            logs = get_recent_logs(lines=50)
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(json.dumps({"logs": logs}, ensure_ascii=False).encode("utf-8"))
        elif self.path == "/api/status":
            proc = get_process_status()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(json.dumps(proc).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description="WQ Alpha Evolution Dashboard")
    parser.add_argument("--port", type=int, default=8050, help="포트 (기본: 8050)")
    parser.add_argument("--host", default="0.0.0.0", help="호스트 (기본: 0.0.0.0)")
    args = parser.parse_args()

    server = HTTPServer((args.host, args.port), DashboardHandler)
    print(f"📊 대시보드 시작: http://localhost:{args.port}")
    print(f"   (Ctrl+C로 종료)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n대시보드 종료")
        server.shutdown()


if __name__ == "__main__":
    main()
