import os
import json
import random
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st
import torch
import torch.nn as nn
from dotenv import load_dotenv

# =============================
# 0) 기본 경로/환경 설정
# =============================
# .env 로드 (프로젝트 루트에 위치)
load_dotenv()

# 프로젝트 루트(스트림릿에서는 작업 폴더 기준이 안전함)
ROOT = Path.cwd()
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

# 환경변수 & Streamlit secrets 우선순위로 API 키 읽기
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", None)

# =============================
# 1) 번역 딕셔너리
# =============================
exercise_type_translation = {
    '근력 훈련': 'Strength',
    '스트레칭': 'Stretching',
    '유산소': 'Cardio',
}

body_part_translation = {
    '복부': 'Abdominals',
    '어깨': 'Shoulders',
    '가슴': 'Chest',
    '이두근': 'Biceps',
    '삼두근': 'Triceps',
    '광배근': 'Lats',
    '햄스트링': 'Hamstrings',
    '중간 등': 'Middle Back',
    '하부 등': 'Lower Back',
    '둔근': 'Glutes',
    '전완근': 'Forearms',
    '승모근': 'Traps',
    '없음': 'x',
}

equipment_translation = {
    '맨몸': 'Body Only',
    '덤벨': 'Dumbbell',
    '바벨': 'Barbell',
    '머신': 'Machine',
    '케이블': 'Cable',
    '케틀벨': 'Kettlebells',
    '밴드': 'Bands',
    '폼롤러': 'Foam Roll',
}

# =============================
# 2) 유틸 함수
# =============================

def translate_body_parts(body_parts, translation_dict):
    """안전한 번역 함수 (존재하지 않는 키는 무시)"""
    translated = []
    for part in body_parts:
        if part in translation_dict:
            translated.append(translation_dict[part])
    return translated


def get_additional_exercise_info(exercise_name: str) -> str:
    """Gemini API를 호출해 해당 운동의 팁/설명을 간단히 받아옴.
    API 키가 없거나 요청 실패 시, 안내 메시지 반환.
    """
    if not GEMINI_API_KEY:
        return "추가 정보: API 키가 설정되지 않았습니다(.env 또는 Streamlit secrets)."

    try:
        url = f"https://generativelanguage.googleapis.com/v1/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
        headers = {"Content-Type": "application/json"}
        body = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": (
                                f"운동 '{exercise_name}'에 대한 정보를 간단하고 간결하게 제공해줘. "
                                "올바른 자세, 주의사항, 추가 팁을 3~5줄 내로 설명해줘."
                            )
                        }
                    ]
                }
            ]
        }

        resp = requests.post(url, headers=headers, data=json.dumps(body), timeout=15)
        if resp.status_code == 200:
            resp_json = resp.json()
            candidate = resp_json.get("candidates", [{}])[0]
            content = candidate.get("content", {})
            parts = content.get("parts", [{}])
            text = parts[0].get("text", "") if parts else ""
            return text.strip() or "추가 정보가 비어있습니다."
        else:
            return f"추가 정보 요청 실패: {resp.status_code} - {resp.text[:200]}"
    except Exception as e:
        return f"추가 정보 요청 중 오류: {e}"


# =============================
# 3) 모델 정의/로딩
# =============================
class ImprovedNN(nn.Module):
    def __init__(self, input_size=28):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.dropout = nn.Dropout(0.3)
        self.fc3 = nn.Linear(64, 3)

    def forward(self, x):
        x = torch.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = torch.relu(self.bn2(self.fc2(x)))
        x = self.fc3(x)
        return x


@st.cache_resource(show_spinner=False)
def load_model_and_scaler(model_dir: Path):
    model_path = model_dir / "gym_model_improved.pth"
    scaler_path = model_dir / "scaler_improved.pkl"

    if not model_path.exists():
        raise FileNotFoundError(f"모델 파일이 없습니다: {model_path}")
    if not scaler_path.exists():
        raise FileNotFoundError(f"스케일러 파일이 없습니다: {scaler_path}")

    model = ImprovedNN(input_size=28)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    scaler = joblib.load(scaler_path)
    return model, scaler


def safe_read_csv(csv_path: Path) -> pd.DataFrame:
    """CSV를 UTF-8 우선, 안되면 CP949로 안전하게 로드."""
    if not csv_path.exists():
        raise FileNotFoundError(f"데이터 파일이 없습니다: {csv_path}")
    try:
        return pd.read_csv(csv_path)
    except UnicodeDecodeError:
        return pd.read_csv(csv_path, encoding="cp949")


@st.cache_data(show_spinner=False)
def load_dataset(data_dir: Path) -> pd.DataFrame:
    csv_path = data_dir / "megaGymDataset.csv"
    df = safe_read_csv(csv_path)
    if "BodyPart" in df.columns:
        df["BodyPart"] = df["BodyPart"].astype(str).str.strip().str.lower()
    return df


# =============================
# 4) 사용자 입력 UI
# =============================

def get_user_input():
    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("나이", min_value=0, max_value=100, value=25)
    with col2:
        weight = st.number_input("몸무게(kg)", min_value=0.0, max_value=200.0, value=70.0)
    with col3:
        height = st.number_input("키(cm)", min_value=0.0, max_value=250.0, value=175.0)

    exp = st.selectbox("운동 경험", ['초보자', '중급자', '숙련자'])
    exercise_type = st.selectbox("운동 유형", list(exercise_type_translation.keys()))
    body_part = st.selectbox("운동 부위", list(body_part_translation.keys()))
    equipment = st.selectbox("운동 장비", list(equipment_translation.keys()))

    # 경험 인코딩
    exp_map = {'초보자': 0, '중급자': 1, '숙련자': 2}
    exp_val = exp_map.get(exp, 0)

    features = [age, weight, height, exp_val]
    # 학습 피처 수(28)에 맞게 패딩
    while len(features) < 28:
        features.append(0)

    translated_body = translate_body_parts([body_part], body_part_translation)
    translated_equip = [equipment_translation[equipment]]

    return features, translated_body, translated_equip, exercise_type


# =============================
# 5) 추천 로직
# =============================

def recommend_exercises(df: pd.DataFrame, predicted_level: int,
                        translated_body_parts, equipment_list, exercise_type):
    # 난이도 필터링
    level_map = ['beginner', 'intermediate', 'expert']
    predicted_level_str = level_map[predicted_level]
    filtered = df[df['Level'].str.lower() == predicted_level_str]

    # 운동 유형 필터링
    ex_type_str = exercise_type_translation.get(exercise_type, "").lower()
    if ex_type_str:
        filtered = filtered[filtered['Type'].str.lower() == ex_type_str]

    # 유산소가 아니면 부위 필터
    if ex_type_str != 'cardio' and translated_body_parts:
        wanted = [bp.strip().lower() for bp in translated_body_parts]
        filtered = filtered[filtered['BodyPart'].str.strip().str.lower().isin(wanted)]

    # 장비 필터링
    if equipment_list:
        wanted_eq = [eq.lower() for eq in equipment_list]
        filtered = filtered[filtered['Equipment'].str.lower().isin(wanted_eq)]

    if filtered.empty:
        st.warning("조건에 맞는 추천이 없습니다. 상위 10개에서 랜덤 제공합니다.")
        filtered = df.head(10)

    # 최대 5개 랜덤 추천
    n = min(5, len(filtered))
    sampled = filtered.sample(n=n, random_state=random.randint(0, 9999))

    # 표로 먼저 보여주기
    st.subheader("추천 운동")
    st.dataframe(sampled[['Title', 'BodyPart', 'Equipment', 'Level', 'Type']])

    # 각 운동에 대한 추가 정보 (Gemini)
    for _, row in sampled.iterrows():
        exercise_name = row['Title']
        st.markdown(f"**{exercise_name}**")
        info = get_additional_exercise_info(exercise_name)
        st.write(info)

    return sampled[['Title', 'BodyPart', 'Equipment', 'Level', 'Type']]


# =============================
# 6) 앱 실행
# =============================

def main():
    st.title("🏋️ 운동 추천 시스템")
    st.caption(".env 또는 Streamlit secrets로 GEMINI_API_KEY를 설정하면 추가 팁을 보여줍니다.")

    # 데이터/모델 로드
    try:
        df = load_dataset(DATA_DIR)
    except Exception as e:
        st.error(f"데이터 로드 실패: {e}")
        st.stop()

    try:
        model, scaler = load_model_and_scaler(MODEL_DIR)
    except Exception as e:
        st.error(f"모델/스케일러 로드 실패: {e}")
        st.stop()

    features, body_parts, equipment_list, exercise_type = get_user_input()

    if st.button("추천 운동 보기"):
        try:
            X = scaler.transform([features])
            X_tensor = torch.tensor(X, dtype=torch.float32)
            with torch.no_grad():
                outputs = model(X_tensor)
                _, predicted = torch.max(outputs, 1)
            predicted_level = int(predicted.item())
            st.success(f"예측 난이도: {['초보자','중급자','숙련자'][predicted_level]}")

            recommend_exercises(df, predicted_level, body_parts, equipment_list, exercise_type)
        except Exception as e:
            st.error(f"예측 중 오류: {e}")


if __name__ == "__main__":
    main()
