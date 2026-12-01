"""사진 한 장이 엘리베이터 장면인지 SigLIP(google/siglip-base-patch16-224, 학습 없이 사진·글 유사도)으로 판단한다.
엘리베이터 / 계단 / 그 밖 글 표현과 비교해 '엘리베이터 최고 유사도 - 나머지 최고 유사도'(차이)를 돌려준다.
추적기(navigator.py)가 load()와 elevator_margin()을 가져다 쓴다. 모델을 못 불러오면 None → Places365로 판단.
시험 (2026-12-01, Mac): 사진 176장 엘리베이터 15장 · 영상 3개 87초 (docs 참고)
글 벡터: 글 처리기(sentencepiece 필요)가 없으면(학교 서버) 미리 계산해 둔 TEXT_FILE을 읽는다.
  표현(GROUPS)을 바꾸면 Mac에서 다시 만든다: .venv/bin/python src/nav/local/scene_siglip.py
"""

from pathlib import Path

import torch

MODEL_ID = "google/siglip-base-patch16-224"
TEXT_FILE = Path(__file__).with_name("siglip_text.pt")  # {"texts": 표현 목록, "feats": 글 벡터}
GROUPS = {"엘리베이터": ["an elevator door", "elevator doors with call buttons", "a person waiting in front of an elevator"],
          "계단": ["a staircase", "stairs going up", "a stairwell with handrails"],
          "그 밖": ["a hallway with office doors", "a long corridor", "a building lobby", "a glass entrance door",
                   "lockers in a hallway", "a bulletin board on a wall"]}


def _vec(x):
    x = getattr(x, "pooler_output", x)  # transformers 5는 출력 묶음, 4는 텐서
    return x / x.norm(dim=-1, keepdim=True)


def text_feats(model, device):
    """표현(GROUPS)의 글 벡터. 글 처리기를 못 쓰면 TEXT_FILE (표현이 같을 때만)."""
    texts = sum(GROUPS.values(), [])
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_ID)
    except ImportError:
        saved = torch.load(TEXT_FILE, map_location="cpu") if TEXT_FILE.is_file() else {}
        if saved.get("texts") != texts:
            raise ImportError(f"글 처리기가 없고 {TEXT_FILE.name}의 표현이 GROUPS와 다름")
        return saved["feats"].to(device)
    with torch.no_grad():
        return _vec(model.get_text_features(**{k: v.to(device) for k, v in tok(texts, padding="max_length",
                                                                                return_tensors="pt").items()}))


def load():
    """(모델, 사진 처리기, 글 벡터, 엘리베이터 표현 번호, 나머지 번호, 장치). 못 불러오면 None → Places365로 판단."""
    try:
        from transformers import AutoImageProcessor, AutoModel
        proc = AutoImageProcessor.from_pretrained(MODEL_ID)
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        model = AutoModel.from_pretrained(MODEL_ID).eval().to(device)
        t = text_feats(model, device)
    except (ImportError, OSError) as e:
        print("SigLIP 못 불러옴:", e)
        return None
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


if __name__ == "__main__":  # Mac에서 TEXT_FILE 만들기 (글 처리기 필요)
    from transformers import AutoModel
    m = AutoModel.from_pretrained(MODEL_ID).eval()
    torch.save({"texts": sum(GROUPS.values(), []), "feats": text_feats(m, "cpu")}, TEXT_FILE)
    print("저장:", TEXT_FILE)
