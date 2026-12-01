"""사진 한 장이 엘리베이터 장면인지 SigLIP(google/siglip-base-patch16-224, 학습 없이 사진·글 유사도)으로 판단한다.
엘리베이터 / 계단 / 그 밖 글 표현과 비교해 '엘리베이터 최고 유사도 - 나머지 최고 유사도'(차이)를 돌려준다.
추적기(navigator.py)가 load()와 elevator_margin()을 가져다 쓴다. 모델을 못 불러오면 None → Places365로 판단.
시험 (2026-12-01, Mac): 사진 176장 엘리베이터 15장 · 영상 3개 87초 (docs 참고)
"""

import torch

MODEL_ID = "google/siglip-base-patch16-224"
GROUPS = {"엘리베이터": ["an elevator door", "elevator doors with call buttons", "a person waiting in front of an elevator"],
          "계단": ["a staircase", "stairs going up", "a stairwell with handrails"],
          "그 밖": ["a hallway with office doors", "a long corridor", "a building lobby", "a glass entrance door",
                   "lockers in a hallway", "a bulletin board on a wall"]}


def _vec(x):
    x = getattr(x, "pooler_output", x)  # transformers 5는 출력 묶음, 4는 텐서
    return x / x.norm(dim=-1, keepdim=True)


def load():
    """(모델, 처리기, 글 벡터, 엘리베이터 표현 번호, 나머지 번호, 장치). 못 불러오면 None (서버: sentencepiece 없음)."""
    try:
        from transformers import AutoModel, AutoProcessor
        proc = AutoProcessor.from_pretrained(MODEL_ID)
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        model = AutoModel.from_pretrained(MODEL_ID).eval().to(device)
    except (ImportError, OSError) as e:
        print("SigLIP 못 불러옴:", e)
        return None
    texts = sum(GROUPS.values(), [])
    with torch.no_grad():
        t = _vec(model.get_text_features(**{k: v.to(device) for k, v in proc(text=texts, padding="max_length",
                                                                              return_tensors="pt").items()}))
    names = [g for g, ps in GROUPS.items() for _ in ps]
    elev = [i for i, n in enumerate(names) if n == "엘리베이터"]
    rest = [i for i, n in enumerate(names) if n != "엘리베이터"]
    return model, proc, t, elev, rest, device


def elevator_margin(m, img):
    """엘리베이터 최고 유사도 - 나머지 최고 유사도. 0보다 크면 엘리베이터 쪽이 가까움."""
    model, proc, t, elev, rest, device = m
    with torch.no_grad():
        s = (_vec(model.get_image_features(**{k: v.to(device) for k, v in proc(images=img, return_tensors="pt").items()})) @ t.T)[0]
    return float(s[elev].max() - s[rest].max())
