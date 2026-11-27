"""판단 지점 17개: Claude 인식으로 만든 기억을 글로 주고 Claude(텍스트만)가 추리하게 한다 (Mac, 게이트웨이, 크레딧 씀).
기억 형식이 추리에 얼마나 영향을 주는지 본다 (ReasonNav: 같은 VLM이라도 기억을 주는 방식에 따라 성공률이 몇 배 차이).

입력: outputs/routes/guide_<목적지>_<구간>_<이름>.jsonl (navigator.py로 영상 경로를 Claude 인식으로 돌린 기록)
  기억은 인식 결과(obs)의 사실만 쓴다. 규칙의 안내 문장·판단(say, action, state)은 넣지 않는다.
형식
  timeline  시간 순서: 초마다 본 것 (문패·벽·거리, 장소, 층 표시, 엘리베이터, 화살표)
  summary   구조 요약: 구간(엘리베이터로 나뉨)마다 본 문패를 처음 본 순서로, 벽별로 + 본 층 표시 + 지금 장면
질문
  act       다음 행동 하나를 고름 (reason_series.py와 같은 선택지)
  hypo      목적지에 대한 추측 최대 3개(주장·다음에 보일 것·확률) + 그 추측에서 나오는 다음 행동

  .venv/bin/python src/eval/reason_claude.py --name claude6 --dry          # 프롬프트만 보기 (크레딧 0)
  .venv/bin/python src/eval/reason_claude.py --name claude6 --limit 20     # 실행 (크레딧 한도 20)
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = next(d for d in Path(__file__).resolve().parents if (d / "data" / "video").is_dir())
sys.path.insert(0, str(ROOT / "src/nav"))
sys.path.insert(0, str(ROOT / "src/eval"))
import claude_client  # noqa: E402
from claude_client import GatewayClient, Ledger  # noqa: E402
from reason_series import ACTIONS  # noqa: E402

SYSTEM = ("너는 시각장애인 실내 길안내 보조다. 사용자는 처음 와 보는 건물에서 목적지 호실을 찾아 걷고 있다. "
          "사진은 없고, 휴대폰 카메라로 본 것을 시스템이 적은 기록만 있다. 인식은 틀릴 수 있다(번호 오독, 벽 쪽 반대).")
# 로컬 모델 실험(reason_series.py)에 있던 상식 문단. 같은 조건으로 비교하려고 --hint로 넣는다.
HINT = ("\n일반 상식: 호실 번호의 첫 자리는 보통 층이다. 복도의 호실 번호는 순서대로 이어지므로, 걸으며 차례로 본 번호가 "
        "목적지 번호에 가까워지면 맞는 방향이고 멀어지면 반대 방향이다. 가끔 맞은편 벽의 번호나 잘못 읽은 번호가 섞인다. "
        "다른 층이면 엘리베이터로 가야 한다.")
ACT_SCHEMA = {"type": "object", "properties": {
    "reason": {"type": "string", "maxLength": 120},
    "next_action": {"type": "string", "enum": ACTIONS}}, "required": ["reason", "next_action"], "additionalProperties": False}
HYPO_SCHEMA = {"type": "object", "properties": {
    "hypotheses": {"type": "array", "items": {"type": "object", "properties": {
        "claim": {"type": "string", "maxLength": 80},
        "expect": {"type": "string", "maxLength": 80},
        "p": {"type": "number"}}, "required": ["claim", "expect", "p"], "additionalProperties": False}},
    "next_action": {"type": "string", "enum": ACTIONS}}, "required": ["hypotheses", "next_action"], "additionalProperties": False}
ASK = {"act": "다음에 사용자가 할 행동 하나를 고르고 근거를 한 줄로 적어라.",
       "hypo": ("목적지가 어디에 있는지(층, 방향)에 대한 추측을 최대 3개 세워라. 추측마다 그 추측이 맞다면 다음에 보일 것"
                "(예: 다음 문패 번호)과 확률을 적어라. 확률 합은 1. 그다음 가장 그럴듯한 추측에 따른 다음 행동 하나를 골라라.")}


def facts(o):
    """한 초의 인식 결과에서 사실만 짧게."""
    out = []
    for p in o.get("plates", []):
        wall = {"왼쪽": "왼쪽 벽", "오른쪽": "오른쪽 벽"}.get(p.get("wall"), "벽 모름")
        out.append(f"문패 {p.get('n') or p.get('name')}({wall}, 약 {p.get('m')}m)")
    if o.get("floor_sign") or o.get("floor"):
        out.append(f"층 표시 '{o.get('floor_sign') or o.get('floor')}'")
    el = o.get("elev") or {}
    if el.get("seen") or el.get("cand"):
        out.append(f"엘리베이터 단서({el.get('why')})")
    for a in o.get("arrows", []):
        out.append(f"화살표 {a.get('to')} {a.get('label') or ''}".strip())
    return out


def segments(recs, upto):
    """기록을 구간별로 [(구간, [(초, 장소, 사실)])], 지금 기록까지."""
    segs = []
    for r in recs:
        if not segs or segs[-1][0] != r["seq"]:
            segs.append((r["seq"], []))
        segs[-1][1].append((r["sec"], (r.get("obs") or {}).get("place", "unknown"), facts(r.get("obs") or {})))
        if r is upto:
            break
    return segs


def timeline(target, segs):
    lines = [f"목적지: {target}호", "시간 순서 기록 (구간이 바뀐 곳은 엘리베이터를 타고 내린 곳):"]
    for i, (_, rows) in enumerate(segs):
        if i:
            lines.append("- (엘리베이터에서 내림, 몇 층인지는 모름)")
        place = None
        for sec, pl, fs in rows:
            if fs or pl != place:
                lines.append(f"- 구간{i + 1} {sec:.0f}초: 장소 {pl}" + (", " + ", ".join(fs) if fs else ""))
            place = pl
    return "\n".join(lines)


def summary(target, segs):
    lines = [f"목적지: {target}호"]
    for i, (_, rows) in enumerate(segs):
        seen, floors, places = {}, [], []
        for sec, pl, fs in rows:
            if pl not in places:
                places.append(pl)
            for f in fs:
                if f.startswith("문패 "):
                    n, rest = f[3:].split("(", 1)
                    seen.setdefault(rest.split(",")[0], [])
                    if n not in seen[rest.split(",")[0]]:
                        seen[rest.split(",")[0]].append(n)
                elif f.startswith("층 표시") and f not in floors:
                    floors.append(f)
        head = f"구간{i + 1}" + (" (엘리베이터에서 내린 뒤, 층 모름)" if i else " (출발)")
        lines.append(f"{head}: 지나온 장소 {' → '.join(places)}")
        for wall, ns in seen.items():
            lines.append(f"  {wall}에서 본 문패 (본 순서): {' → '.join(ns)}")
        if floors:
            lines.append("  " + ", ".join(floors))
    sec, pl, fs = segs[-1][1][-1]
    lines.append(f"지금 ({sec:.0f}초): 장소 {pl}" + (", " + ", ".join(fs) if fs else ", 새로 보이는 것 없음"))
    return "\n".join(lines)


FORMATS = {"timeline": timeline, "summary": summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="claude6")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--formats", default="timeline,summary")
    ap.add_argument("--asks", default="act,hypo")
    ap.add_argument("--limit", type=float, default=20.0, help="이번 실행 크레딧 한도")
    ap.add_argument("--dry", action="store_true", help="프롬프트만 출력")
    ap.add_argument("--hint", action="store_true", help="상식 문단(HINT)을 시스템 프롬프트에 넣음")
    ap.add_argument("--ids", default=None, help="이 지점만 (쉼표)")
    ap.add_argument("--no-think", action="store_true", help="생각 끄기 (Haiku는 원래 꺼져 있음)")
    ap.add_argument("--out", default=str(ROOT / "outputs/kyj/reason_claude.jsonl"))
    a = ap.parse_args()
    if a.no_think:
        claude_client.THINKING[a.model] = {"type": "disabled"} if "haiku" in a.model else {"type": "between_tools"}  # Sonnet 5.5는 between_tools가 "생각 안 함"
    gt = json.load(open(ROOT / "data/video/checkpoints.json", encoding="utf-8"))
    client = None if a.dry else GatewayClient(a.model, ledger=Ledger(a.limit))
    out = None if a.dry else open(a.out, "a", encoding="utf-8")
    score = {}
    for cp in gt["checkpoints"]:
        if a.ids and cp["id"] not in a.ids.split(","):
            continue
        spec = gt["routes"][cp["route"]]
        tag = "_".join(s.split("_")[0] for s in spec["segments"])
        recs = [json.loads(x) for x in open(ROOT / f"outputs/routes/guide_{spec['target']}_{tag}_{a.name}.jsonl", encoding="utf-8")]
        seq = spec["segments"][cp["seg"]]
        upto = next((r for r in recs if r["seq"] == seq and r["sec"] == cp["sec"]), recs[-1])
        segs = segments(recs, upto)
        for fm in a.formats.split(","):
            mem = FORMATS[fm](spec["target"], segs)
            for ask in a.asks.split(","):
                prompt = mem + "\n\n" + ASK[ask]
                if a.dry:
                    print(f"===== {cp['id']} {fm} {ask} 정답 {cp['action']}\n{prompt}\n")
                    continue
                res = client.call(SYSTEM + (HINT if a.hint else ""), [{"type": "text", "text": prompt}], ACT_SCHEMA if ask == "act" else HYPO_SCHEMA,
                                  max_tokens=500, kind="reason")
                ans = res.data
                hit = bool(ans) and ans.get("next_action") in cp["action"]
                score.setdefault((fm, ask), []).append(hit)
                out.write(json.dumps({"model": a.model, "hint": a.hint, "think": not a.no_think, "format": fm, "ask": ask, "id": cp["id"], "gold": cp["action"],
                                      "answer": ans, "hit": hit, "seconds": res.seconds, "error": res.error},
                                     ensure_ascii=False) + "\n")
                out.flush()
                print(f"{cp['id']:>3} {fm:8s} {ask:4s} {'O' if hit else 'X'} 정답 {'/'.join(cp['action'])} → "
                      f"{json.dumps(ans, ensure_ascii=False)[:200]}", flush=True)
    if score:
        print(f"\n| 형식 | 질문 | 다음 행동 맞음 |\n|---|---|---|")
        for (fm, ask), hs in score.items():
            print(f"| {fm} | {ask} | {sum(hs)}/{len(hs)} |")
        print(f"크레딧 {client.ledger.total:.2f} ({client.ledger.calls}번)")


if __name__ == "__main__":
    main()
