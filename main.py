import cv2
import numpy as np
import easyocr
import re
import pandas as pd
import FinanceDataReader as fdr
import Levenshtein
from google.colab import files
import os

# 1. 상장사 리스트 로드
print("📢 상장사 목록을 불러오는 중...")
try:
    krx_names = fdr.StockListing("KRX")["Name"].tolist()
except:
    krx_names = []

# 2. OCR 리더기 초기화 (함수 밖에서 로드하여 속도 최적화)
# GPU가 없다면 gpu=False로 유지, 코랩 가속기(T4) 사용 시 True로 변경 권장
reader = easyocr.Reader(['ko', 'en'], gpu=False)

def h2j(text):
    """한글 조각 분해 원칙 (구조적 유사도 추출)"""
    CHOSUNG = ['ㄱ', 'ㄲ', 'ㄴ', 'ㄷ', 'ㄸ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅃ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅉ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ']
    JUNGSUNG = ['ㅏ', 'ㅐ', 'ㅑ', 'ㅒ', 'ㅓ', 'ㅔ', 'ㅕ', 'ㅖ', 'ㅗ', 'ㅘ', 'ㅙ', 'ㅚ', 'ㅛ', 'ㅜ', 'ㅝ', 'ㅞ', 'ㅟ', 'ㅠ', 'ㅡ', 'ㅢ', 'ㅣ']
    JONGSUNG = ['', 'ㄱ', 'ㄲ', 'ㄳ', 'ㄴ', 'ㄵ', 'ㄶ', 'ㄷ', 'ㄹ', 'ㄺ', 'ㄻ', 'ㄼ', 'ㄽ', 'ㄾ', 'ㄿ', 'ㅀ', 'ㅁ', 'ㅂ', 'ㅄ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ']
    res = ""
    for c in text:
        if '가' <= c <= '힣':
            code = ord(c) - ord('가')
            res += CHOSUNG[code // 588] + JUNGSUNG[(code // 28) % 21] + JONGSUNG[code % 28]
        else: res += c
    return res

def normalize_visual_shape(text):
    """[시각적 획 통합 원칙]"""
    text = text.upper().replace(" ", "")
    shape_map = {
        'W': 'XV', 'DL': '노타', 'D': 'ㄴ', 'L': 'ㄴ', ',': '', '.': ''
    }
    for target, replacement in shape_map.items():
        text = text.replace(target, replacement)
    return text

def microscopic_correct(n):
    """통합 보정 엔진"""
    n_clean = re.sub(r'[0-9]', '', n)
    n_norm = normalize_visual_shape(n_clean)
    
    if not n_norm or n_norm in krx_names: return n_norm
    
    has_hangul = any('가' <= c <= '힣' for c in n_norm)
    n_compare = h2j(n_norm)
    
    candidates = []
    for s in krx_names:
        s_norm = normalize_visual_shape(s)
        s_compare = h2j(s_norm)
        
        len_limit = 2 if has_hangul else 3
        if abs(len(s_norm) - len(n_norm)) <= len_limit:
            dist = Levenshtein.distance(n_compare, s_compare)
            similarity = 1 - (dist / max(len(n_compare), len(s_compare)) if max(len(n_compare), len(s_compare)) > 0 else 1)
            if s_norm.startswith(n_norm[0]) if n_norm else False:
                similarity += 0.2
            candidates.append((s, similarity))
            
    if not candidates: return n_norm
    candidates.sort(key=lambda x: x[1], reverse=True)
    best_s, best_sim = candidates[0]
    
    threshold = 0.6 if not has_hangul or len(n_norm) <= 2 else 0.52
    return best_s if best_sim >= threshold else n_norm

def final_integrated_processor(img_path):
    """이미지 처리 및 보정 로직"""
    img = cv2.imread(img_path)
    if img is None:
        print(f"❌ '{img_path}' 파일을 읽을 수 없습니다.")
        return

    img_res = cv2.resize(cv2.convertScaleAbs(img, alpha=1.5), None, fx=3.5, fy=3.5, interpolation=cv2.INTER_LANCZOS4)
    gray = cv2.cvtColor(img_res, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (3,3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 10)
    
    results = []
    col_w = img_res.shape[1] // 4

    for i in range(4):
        c_start, c_end = i * col_w, (i + 1) * col_w
        h_sum = np.sum(thresh[:, c_start:c_end], axis=1)
        line_limit = np.mean(h_sum) * 0.4
        
        rows = []; in_line, start = False, 0
        for idx, val in enumerate(h_sum):
            if not in_line and val > line_limit: in_line, start = True, idx
            elif in_line and val < line_limit:
                if idx - start > 18: rows.append((start, idx))
                in_line = False
        
        for r_start, r_end in rows:
            chip = img_res[max(0, r_start-3):min(img_res.shape[0], r_end+3), c_start:c_end]
            name_area = chip[:, :int(chip.shape[1]*0.72)]
            
            # 전역 변수 reader 사용
            name_raw = reader.readtext(name_area, detail=0)
            name_text = "".join(name_raw).replace(" ", "")
            refined_name = microscopic_correct(name_text) 
            
            if len(refined_name) >= 2:
                results.append({'기둥': f"{i+1}번", '종목명': refined_name})

    df = pd.DataFrame(results).drop_duplicates(subset=['종목명'], keep='first')
    print("\n" + "="*55 + "\n🎯 [통합 원칙] 한글 자모 & 영문 형상 복구 결과\n" + "="*55)
    print(df.to_string(index=False))

# --- 실행부: 여기서 파일을 업로드하면 바로 분석됩니다 ---
uploaded = files.upload()

if uploaded:
    for filename in uploaded.keys():
        final_integrated_processor(filename)
else:
    print("파일이 업로드되지 않았습니다.")
