"""비교 실험: VLFM(Yokoyama 외, ICRA 2024, github.com/bdaiinstitute/vlfm 584ed56)의 판단 규칙을 층 시뮬레이터에 옮김.

  .venv/bin/python src/sim/baseline_vlfm.py            # 조건별로 VLFM식과 우리(Navigator)를 같은 층·같은 시작점에서
  .venv/bin/python src/sim/baseline_vlfm.py --n 10

옮긴 규칙 (원본 파일):
  1. 처음에 제자리 한 바퀴, 30°씩 12장 (policy/habitat_policies.py _initialize)
  2. 사진마다 '목적지가 앞에 있을 것 같다' 점수 하나(BLIP-2 이미지·글 유사도)를 시야 부채꼴에 칠함.
     부채꼴 가운데일수록 확신이 큼: cos²(각/(FOV/2)·90°)을 0.25~1로. 겹치면 확신 가중 평균 (mapping/value_map.py)
  3. 프런티어(본 곳과 안 본 곳의 경계) 중 값이 가장 큰 곳으로. 직전 프런티어의 값이 0.01 넘게 떨어지지 않았으면 그대로
     (policy/itm_policy.py _get_best_frontier)
  4. 목적지가 한 번 검출되면 가장 가까운 검출로 가서 0.9m 안에서 멈춤. 다시 확인하지 않음.
     프런티어가 없으면 멈춤 (policy/base_objectnav_policy.py)
  5. 위치를 정확히 앎 (Habitat GPS+나침반). 우리는 걸음 수·방위로 추정하므로 VLFM 쪽에 유리한 조건.

바꾼 점 (가정, 보고서에 밝힐 것):
  - BLIP-2 점수 대신 번호는 사진 속 문패 중 목적지와 가장 가까운 번호로 exp(-|차|/10), 못 읽었으면 0
    (BLIP-2보다 번호 감각을 후하게 줌). 이름은 목적지 이름을 보면 1, 아니면 0.
    표지판은 목적지가 있는 가지 쪽만 1 (원본은 사진 전체에 점수 하나라 가지를 못 가름: 이것도 후하게 줌)
  - 복도에서는 프런티어가 걸을수록 앞으로 밀리므로 '같은 프런티어'를 (복도, 방향)으로 봄 (원본은 0.5m 안)
  - 값이 같으면 가까운 프런티어 (원본은 정렬 순서). 순환 막기(acyclic_enforcer)는 뺌
  - 사람에게는 우리와 같은 말("뒤로 돌아", "왼쪽 복도로", 제자리 "한 바퀴")로 움직이게 함
"""

import argparse
import heapq
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_floor  # noqa: E402
import floor as fw  # noqa: E402
import stress  # noqa: E402  (불러오면 조건 스위치만 걸림, ON이 비면 그대로)
import world  # noqa: E402

SPIN = 12          # 처음 한 바퀴 사진 수 (30°씩)
STOP_M = 0.9       # 검출한 목적지에서 이 거리 안이면 멈춤 (pointnav_stop_radius)
MIN_CONF = 0.25    # 부채꼴 가장자리 확신 (value_map._min_confidence)
STICK = 0.01       # 직전 프런티어를 유지하는 값 차이
NUM_SCALE = 10.0   # 번호 점수 exp(-|차|/NUM_SCALE): 가정


class VLFM:
    """bench_floor.episode의 nav 자리. step(t, observed, steps, heading) → {"say", "action"}."""

    def __init__(self, fl, w, target):
        self.fl, self.w, self.target = fl, w, target
        self.n, self.seen, self.branch, self.photos, self.goals = 0, {}, {}, [], []
        self.last, self.told, self.prev = None, None, None

    # ---------------------------------------------------------------- 지도
    def cor(self, c):
        return self.fl["corridors"][c]

    def heading(self, c, axis_deg):  # 복도 축 기준 각(왼쪽 +) → 방위(0 북, 90 동)
        return (self.cor(c)["ang"] - axis_deg) % 360

    def note(self, obs):
        w = self.w
        L = self.cor(w.c)["length"]
        span = [w.x, w.x]
        for q in self.cor(w.c)["junc"]:  # 방금 갈림길을 건너왔으면 그 갈림길부터 지금까지 걸은 곳
            if self.prev and q["to"] == self.prev[0] and abs(q["tx"] - self.prev[1]) < world.WALK_MPS * bench_floor.DT + 0.01:
                span = [min(span[0], q["x"]), max(span[1], q["x"])]
        if self.prev and self.prev[0] == w.c:
            span = [min(span[0], self.prev[1]), max(span[1], self.prev[1])]
        cam = (0.0 if w.h > 0 else 180.0) + w.yaw
        a = (cam + 180) % 360 - 180
        far = min(obs["depth"]["far_m"], fw.JUNC_SEE)  # 옆으로 트인 곳은 이 거리 안에서만 보임 (우리 쪽 obs["junction"]과 같음)
        look = 1 if abs(a) < 1 else -1 if abs(a) > 179 else 0  # 복도 축을 따라 보는 방향 (원본은 깊이로 360° 다 봄)
        if look > 0:
            span[1] = max(span[1], min(L, w.x + far))
        elif look < 0:
            span[0] = min(span[0], max(0.0, w.x - far))
        iv = sorted(self.seen.get(w.c, []) + [span])  # 본 구간들 (떨어진 조각은 따로)
        merged = [iv[0]]
        for lo, hi in iv[1:]:
            if lo <= merged[-1][1] + 0.01:
                merged[-1] = [merged[-1][0], max(merged[-1][1], hi)]
            else:
                merged.append([lo, hi])
        self.seen[w.c] = merged
        self.photos.append((*fw.point(self.cor(w.c), w.x), self.heading(w.c, cam), self.score(obs)))
        js = [q for q in self.cor(w.c)["junc"] if look and -0.3 <= (q["x"] - w.x) * look <= fw.JUNC_SEE]
        if js:  # 옆으로 트인 곳 (뒤를 볼 때도)
            jj = min(js, key=lambda q: abs(q["x"] - w.x))
            op = fw.opens(self.fl, w.c, jj, look)
            for rel, (c2, x2, s2) in op.items():
                if rel != "ahead" and c2 not in self.seen:
                    self.branch[(c2, s2)] = x2
            jp = fw.point(self.cor(w.c), jj["x"])
            for s in (obs.get("junction") or {}).get("signs", []):  # 표지판: 그 가지 쪽을 보는 가상 사진 (목적지가 있으면 1)
                c2, x2, s2 = op[s["dir"]]
                self.photos.append((*jp, self.heading(c2, 0 if s2 > 0 else 180), 1.0 if s["match"] else 0.0))
        self.branch = {k: v for k, v in self.branch.items() if k[0] not in self.seen}
        self.prev = (w.c, w.x)
        for p in obs["plates"]:
            if p["n"] == self.target:
                self.goal_from(p["m"])
        if obs.get("dest", {}).get("seen"):
            self.goal_from(obs["dest"]["m"] or 2.0)

    def score(self, obs):
        if self.target.isdigit():
            ns = [int(p["n"]) for p in obs["plates"] if p["n"].isdigit()]
            return max((math.exp(-abs(n - int(self.target)) / NUM_SCALE) for n in ns), default=0.0)
        return 1.0 if obs.get("dest", {}).get("seen") else 0.0

    def goal_from(self, m):
        w = self.w
        cy = math.cos(math.radians(w.yaw))
        dx = math.sqrt(max(m * m - (world.WIDTH / 2) ** 2, 0.0)) if abs(cy) > 0.5 else 0.0
        x = min(max(w.x + w.h * (1 if cy >= 0 else -1) * dx, 0.0), self.cor(w.c)["length"])
        self.goals.append((w.c, x))

    def value(self, q):
        num = den = 0.0
        for x, y, hd, s in self.photos:
            d = math.dist((x, y), q)
            if d > world.SEE_M + 0.01:
                continue
            a = 0.0 if d < 0.1 else abs((math.degrees(math.atan2(q[0] - x, q[1] - y)) - hd + 180) % 360 - 180)
            if a > world.FOV / 2:
                continue
            c = MIN_CONF + (1 - MIN_CONF) * math.cos(math.radians(a / (world.FOV / 2) * 90)) ** 2
            num, den = num + c * s, den + c
        return num / den if den else 0.0

    def frontiers(self):
        out = []
        for c, ivs in self.seen.items():
            L = self.cor(c)["length"]
            for lo, hi in ivs:
                if lo > 0.01:
                    out.append(((c, -1, round(lo)), (c, max(0.0, lo - 1))))
                if hi < L - 0.01:
                    out.append(((c, 1, round(hi)), (c, min(L, hi + 1))))
        for (c2, s2), x2 in self.branch.items():
            out.append(((c2, s2), (c2, min(max(x2 + s2, 0.0), self.cor(c2)["length"]))))
        return out

    # ---------------------------------------------------------------- 길 (알게 된 복도만)
    def route(self, goal):
        """(복도, x) 노드로 다익스트라: 같은 복도는 거리, 갈림길은 건너감. → (거리, 노드 목록)"""
        known = set(self.seen) | {c for c, _ in self.branch}
        start = (self.w.c, self.w.x)
        nodes = {start, goal}
        for c in known:
            for j in self.cor(c)["junc"]:
                if j["to"] in known:
                    nodes |= {(c, j["x"]), (j["to"], j["tx"])}
        dist, prev, pq = {start: 0.0}, {}, [(0.0, start)]
        while pq:
            d, u = heapq.heappop(pq)
            if u == goal:
                break
            if d > dist[u]:
                continue
            nb = [(v, abs(v[1] - u[1])) for v in nodes if v[0] == u[0] and v != u]
            nb += [((j["to"], j["tx"]), 0.0) for j in self.cor(u[0])["junc"] if abs(j["x"] - u[1]) < 1e-6 and (j["to"], j["tx"]) in nodes]
            for v, wgt in nb:
                if d + wgt < dist.get(v, math.inf):
                    dist[v], prev[v] = d + wgt, u
                    heapq.heappush(pq, (d + wgt, v))
        if goal not in dist:
            return math.inf, []
        path = [goal]
        while path[-1] != start:
            path.append(prev[path[-1]])
        return dist[goal], path[::-1]

    def go(self, goal):
        w = self.w
        _, path = self.route(goal)
        if len(path) < 2:
            return []
        nxt = path[1]
        if nxt[0] != w.c:  # 지금 갈림길 위 (드묾): 걸으면 넘어감
            return []
        d = w.h if abs(nxt[1] - w.x) <= 0.3 else 1 if nxt[1] > w.x else -1
        say = []
        if d != w.h:
            self.told = None
            say.append("뒤로 돌아 주세요.")
        if len(path) >= 3 and path[2][0] != w.c:  # nxt가 꺾을 갈림길: 돌아서는 같은 말에 함께 (사람이 돌고 나서 그 갈림길에서)
            between = [j for j in self.cor(w.c)["junc"] if 0.01 < (j["x"] - w.x) * d < (nxt[1] - w.x) * d - 0.01]
            j = next(j for j in self.cor(w.c)["junc"] if abs(j["x"] - nxt[1]) < 1e-6 and j["to"] == path[2][0])
            after = path[3] if len(path) >= 4 else goal
            s2 = 1 if after[1] > path[2][1] else -1
            rel = next((r for r, v in fw.opens(self.fl, w.c, j, d).items() if v[0] == path[2][0] and v[2] == s2), None)
            if not between and rel in ("left", "right") and self.told != (w.c, j["x"], rel):
                self.told = (w.c, j["x"], rel)
                say.append(f"갈림길에서 {'왼쪽' if rel == 'left' else '오른쪽'} 복도로 가세요.")
        return say

    # ---------------------------------------------------------------- 한 걸음
    def step(self, t, observed, steps=None, heading=None):
        obs = observed["obs"]
        self.n += 1
        self.note(obs)
        if self.n == 1:
            return {"say": ["제자리에서 휴대폰을 들고 천천히 한 바퀴 돌며 비춰 주세요."], "action": "둘러보기"}
        if self.n < SPIN:
            return {"say": [], "action": "둘러보기"}
        w = self.w
        if self.goals:
            gs = [(self.route(g)[0], g) for g in self.goals]
            d, g = min(gs)
            if g[0] == w.c and abs(g[1] - w.x) <= STOP_M:
                return {"say": ["도착했습니다."], "action": "도착"}
            if d < math.inf:
                return {"say": self.go(g), "action": "목적지로"}
        fs = self.frontiers()
        if not fs:
            return {"say": ["찾지 못했습니다."], "action": "멈춤"}
        scored = [(self.value(fw.point(self.cor(p[0]), p[1])), self.route(p)[0], k, p) for k, p in fs]
        scored = [s for s in scored if s[1] < math.inf]
        if not scored:
            return {"say": ["찾지 못했습니다."], "action": "멈춤"}
        pick = next((s for s in scored if self.last and s[2][:2] == self.last[0][:2] and s[0] + STICK > self.last[1]), None)
        pick = pick or min(scored, key=lambda s: (-round(s[0], 6), s[1]))
        self.last = (pick[2], pick[0])
        return {"say": self.go(pick[3]), "action": "탐색"}


# -------------------------------------------------------------------- 비교
COND = {"기준": set(), "인식 오류": {"err"}, "없는 목적지": {"missing"}, "센서 오차": {"sensor"}}


def run(policy, kinds, n, mode, signs):
    rows = []
    for k in kinds:
        for s in range(n):
            stress._rng.seed(s)
            rows.append(bench_floor.episode(k, s, mode, signs, policy=policy))
    return rows


def summary(rows):
    ok = [r for r in rows if r["success"]]
    if "missing" in stress.ON:
        return {"못 찾음 알림": sum(r["end"] == "못 찾음" for r in rows), "거짓 도착": sum(r["end"] in ("도착", "가능성 높음") for r in rows),
                "시간 초과": sum(r["end"] == "시간 초과" for r in rows), "n": len(rows)}
    return {"성공": len(ok), "잘못 도착": sum(r["wrong_arrival"] for r in rows), "n": len(rows),
            "시간(중)": round(statistics.median(r["t"] for r in ok), 1) if ok else None,
            "사진(평균)": round(statistics.mean(r["t"] / bench_floor.DT + 1 for r in rows), 1),
            "안내 말(평균)": round(statistics.mean(r["says"] for r in rows), 1),
            "헛걸음(중)": round(statistics.median(r["extra"] for r in ok), 1) if ok else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--cond", nargs="*", default=list(COND))
    a = ap.parse_args()
    world.RANGE = 5.0
    orig = fw.observe
    erng = random.Random(0)

    def observe(fl, w, target):  # 인식 오류: 단일 복도 시뮬레이터(bench.py --err 1)와 같은 오류를 층에도
        obs = orig(fl, w, target)
        return world.add_errors(fl["corridors"][w.c], obs, erng) if "err" in stress.ON else obs

    fw.observe = observe
    vlfm = lambda fl, w, tgt: VLFM(fl, w, stress._target(tgt))  # noqa: E731
    for c in a.cond:
        stress.ON.clear()
        stress.ON.update(COND[c])
        world.ERR.update(world.ERR_PRESETS[1 if "err" in COND[c] else 0])
        print(f"== {c}")
        for mode, signs in (("number", 0.0),) if "err" in COND[c] else (("number", 0.0), ("name", 0.0), ("name", 1.0)):  # 인식 오류는 번호 문패 오류
            label = {"number": "번호"}.get(mode, "이름") + (" +표지판" if signs else "")
            for name, pol in (("VLFM식", vlfm), ("우리", None)):
                erng.seed(0)
                print(f"  {label:9s} {name:6s} {summary(run(pol, list(fw.FLOORS), a.n, mode, signs))}", flush=True)


if __name__ == "__main__":
    main()
