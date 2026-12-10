"""
PassTeacher 2026: 예비 교사 임용면접 AI 튜터
Streamlit 메인 애플리케이션
"""

import hashlib
import html
import os
from datetime import datetime
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from gemini_engine import (
    AVAILABLE_MODELS,
    GeminiEngineError,
    evaluate_interview_answer,
    generate_interview_question,
    transcribe_audio_answer,
)
from prompt_templates import (
    DEFAULT_SAMPLE_QUESTION,
    EDUCATION_OFFICES,
    INTERVIEW_TOPICS,
    QUESTION_TYPES,
    RUBRIC_LEVELS,
    SAMPLE_USER_ANSWER,
)

try:
    from audio_recorder_streamlit import audio_recorder

    HAS_AUDIO_RECORDER = True
except ImportError:
    HAS_AUDIO_RECORDER = False

load_dotenv()

# ---------------------------------------------------------------------------
# 페이지 기본 설정
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PassTeacher 2026 | 예비 교사 임용면접 AI 튜터",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# 커스텀 CSS (네이비/블루 포인트, 소프트 그레이 배경, 카드형 컨테이너)
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
    /* 전체 배경 및 타이포그래피 */
    .stApp {
        background-color: #F4F6F9;
    }
    .main .block-container {
        padding-top: 1.4rem;
        padding-bottom: 3rem;
        max-width: 1420px;
    }

    /* 상단 히어로 배너 */
    .hero-banner {
        background: linear-gradient(135deg, #0F296B 0%, #1E3A8A 55%, #2563EB 100%);
        color: #FFFFFF;
        padding: 1.35rem 1.75rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 6px 20px rgba(30, 58, 138, 0.16);
        display: flex;
        flex-direction: column;
        gap: 0.45rem;
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0;
        color: #FFFFFF;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        color: #DBEAFE;
        margin: 0;
        line-height: 1.45;
    }
    .hero-meta-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.35rem;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #FFFFFF;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    /* 카드형 컨테이너 */
    .edu-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.2rem 1.35rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .edu-card-header {
        font-size: 1.05rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.75rem;
        display: flex;
        align-items: center;
        gap: 0.45rem;
        border-bottom: 1px solid #F1F5F9;
        padding-bottom: 0.5rem;
    }

    /* 문항 메타 배지 */
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-bottom: 0.75rem;
    }
    .badge-navy {
        background-color: #EEF2FF;
        color: #1E3A8A;
        border: 1px solid #C7D2FE;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .badge-blue {
        background-color: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .badge-slate {
        background-color: #F1F5F9;
        color: #475569;
        border: 1px solid #CBD5E1;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    /* 상황 제시문 박스 */
    .scenario-box {
        background-color: #F8FAFC;
        border-left: 4px solid #1E3A8A;
        padding: 0.95rem 1.1rem;
        border-radius: 0 8px 8px 0;
        color: #1E293B;
        font-size: 0.94rem;
        line-height: 1.65;
        margin-bottom: 0.85rem;
    }
    .subq-item {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.65rem 0.9rem;
        margin-bottom: 0.45rem;
        font-size: 0.92rem;
        font-weight: 600;
        color: #0F172A;
        line-height: 1.5;
    }

    /* 루브릭 배지 & 점수 카드 */
    .score-hero-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.35rem;
        text-align: center;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.05);
        height: 100%;
    }
    .score-number {
        font-size: 3rem;
        font-weight: 800;
        line-height: 1.1;
        margin: 0.35rem 0;
    }
    .rubric-pill {
        display: inline-block;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        font-size: 0.88rem;
        font-weight: 700;
        margin-bottom: 0.6rem;
    }

    /* 피드백 카드 */
    .feedback-box-green {
        background-color: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-left: 5px solid #16A34A;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        height: 100%;
    }
    .feedback-box-amber {
        background-color: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 5px solid #D97706;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        height: 100%;
    }
    .keyword-tag {
        display: inline-block;
        background-color: #FEF2F2;
        color: #B91C1C;
        border: 1px solid #FECACA;
        border-radius: 6px;
        padding: 0.22rem 0.6rem;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 0.18rem 0.25rem 0.18rem 0;
    }
    .suggestion-card {
        background-color: #FFFFFF;
        border: 1px solid #DBEAFE;
        border-left: 5px solid #2563EB;
        border-radius: 10px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.7rem;
        box-shadow: 0 1px 4px rgba(37, 99, 235, 0.06);
    }

    /* Side-by-Side 비교 박스 */
    .compare-box-user {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-top: 4px solid #64748B;
        border-radius: 10px;
        padding: 1.1rem 1.2rem;
        line-height: 1.72;
        font-size: 0.93rem;
        color: #334155;
        white-space: pre-wrap;
    }
    .compare-box-model {
        background-color: #F8FAFF;
        border: 1px solid #BFDBFE;
        border-top: 4px solid #1E3A8A;
        border-radius: 10px;
        padding: 1.1rem 1.2rem;
        line-height: 1.72;
        font-size: 0.93rem;
        color: #0F172A;
        white-space: pre-wrap;
    }

    /* 글자 수 카운터 바 */
    .stat-strip {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.45rem 0.85rem;
        font-size: 0.82rem;
        color: #475569;
        margin-top: -0.35rem;
        margin-bottom: 0.75rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 유틸리티 함수
# ---------------------------------------------------------------------------
def resolve_api_key() -> tuple[str, str]:
    """st.secrets, 환경변수(.env), session_state 순으로 Gemini API 키를 확인합니다."""
    secret_key = ""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            secret_key = str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        secret_key = ""

    if secret_key:
        return secret_key, "secrets"

    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key, "env"

    manual_key = st.session_state.get("manual_api_key", "").strip()
    if manual_key:
        return manual_key, "manual"

    return "", "none"


def init_session_state() -> None:
    """애플리케이션 세션 상태를 초기화합니다."""
    defaults: Dict[str, Any] = {
        "current_question": DEFAULT_SAMPLE_QUESTION.copy(),
        "is_sample_question": True,
        "answer_text": "",
        "pending_answer_text": None,
        "evaluation_result": None,
        "evaluated_answer_snapshot": "",
        "evaluated_question_snapshot": None,
        "last_audio_hash": "",
        "last_stt_text": "",
        "manual_api_key": "",
        "chk_step1": False,
        "chk_step2": False,
        "chk_step3": False,
        "chk_step4": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def apply_pending_answer_text() -> None:
    """위젯 렌더링 전에 예약된 답변 텍스트 업데이트를 안전하게 반영합니다."""
    if st.session_state.get("pending_answer_text") is not None:
        st.session_state["answer_text"] = st.session_state["pending_answer_text"]
        st.session_state["pending_answer_text"] = None


def cb_clear_answer() -> None:
    """답변 입력창 초기화 콜백."""
    st.session_state["answer_text"] = ""


def cb_load_sample_answer() -> None:
    """예시 답변 불러오기 콜백."""
    st.session_state["answer_text"] = SAMPLE_USER_ANSWER


def calc_text_stats(text: str) -> Dict[str, Any]:
    """공백 포함/제외 글자 수 및 예상 구술 시간을 계산합니다."""
    with_spaces = len(text)
    without_spaces = len(text.replace(" ", "").replace("\n", "").replace("\t", ""))
    # 한국어 면접 평균 발화 속도 약 320자/분(공백 포함 기준)
    total_seconds = int(round((with_spaces / 320.0) * 60)) if with_spaces > 0 else 0
    mins, secs = divmod(total_seconds, 60)
    return {
        "with_spaces": with_spaces,
        "without_spaces": without_spaces,
        "time_label": f"약 {mins}분 {secs:02d}초" if total_seconds > 0 else "0분 00초",
    }


def render_countdown_timer() -> None:
    """비차단(Non-blocking) 클라이언트 사이드 10분 카운트다운 타이머 위젯."""
    timer_html = """
    <div style="
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 14px 16px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    ">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
            <span style="font-size:14px; font-weight:700; color:#1E3A8A;">⏱️ 실전 답변 타이머 (10분 카운트다운)</span>
            <select id="presetSelect" onchange="changePreset()" style="
                font-size:12px; padding:3px 8px; border-radius:6px; border:1px solid #CBD5E1; color:#334155; background:#F8FAFC;
            ">
                <option value="600" selected>구상/답변 10분 (600초)</option>
                <option value="300">즉답형 5분 (300초)</option>
                <option value="180">요약 연습 3분 (180초)</option>
            </select>
        </div>

        <div style="display:flex; align-items:center; justify-content:space-between; gap:12px;">
            <div id="timerDisplay" style="
                font-size: 32px;
                font-weight: 800;
                font-variant-numeric: tabular-nums;
                color: #0F172A;
                letter-spacing: 0.04em;
            ">10:00</div>

            <div style="display:flex; gap:6px;">
                <button id="startPauseBtn" onclick="toggleTimer()" style="
                    background:#1E3A8A; color:#FFFFFF; border:none; border-radius:8px;
                    padding:7px 14px; font-size:13px; font-weight:600; cursor:pointer;
                ">▶ 시작</button>
                <button onclick="resetTimer()" style="
                    background:#F1F5F9; color:#334155; border:1px solid #CBD5E1; border-radius:8px;
                    padding:7px 12px; font-size:13px; font-weight:600; cursor:pointer;
                ">↺ 초기화</button>
            </div>
        </div>

        <div style="width:100%; height:6px; background:#E2E8F0; border-radius:999px; margin-top:10px; overflow:hidden;">
            <div id="progressBar" style="width:100%; height:100%; background:#2563EB; transition: width 0.3s ease;"></div>
        </div>
        <div id="timerStatus" style="font-size:11.5px; color:#64748B; margin-top:5px;">
            실제 시험장과 동일하게 시간을 재며 4단 구조로 답변해 보세요.
        </div>
    </div>

    <script>
        let totalSeconds = 600;
        let remaining = 600;
        let intervalId = null;
        let running = false;

        function formatTime(sec) {
            const m = Math.floor(sec / 60);
            const s = sec % 60;
            return String(m).padStart(2, '0') + ':' + String(s).padStart(2, '0');
        }

        function updateUI() {
            const display = document.getElementById('timerDisplay');
            const bar = document.getElementById('progressBar');
            const status = document.getElementById('timerStatus');
            display.textContent = formatTime(remaining);

            const pct = totalSeconds > 0 ? (remaining / totalSeconds) * 100 : 0;
            bar.style.width = pct + '%';

            if (remaining === 0) {
                display.style.color = '#DC2626';
                bar.style.background = '#DC2626';
                status.textContent = '⏰ 제한 시간이 종료되었습니다! 마무리를 정리해 보세요.';
                status.style.color = '#DC2626';
            } else if (remaining <= 60) {
                display.style.color = '#D97706';
                bar.style.background = '#D97706';
                status.textContent = '⚠️ 1분 이하 남았습니다. 4단계(기대효과 및 교사 다짐)로 마무리하세요!';
                status.style.color = '#D97706';
            } else {
                display.style.color = '#0F172A';
                bar.style.background = '#2563EB';
                status.textContent = running ? '진행 중... 두괄식 결론과 구체적 방안을 조리 있게 전개하세요.' : '실제 시험장과 동일하게 시간을 재며 4단 구조로 답변해 보세요.';
                status.style.color = '#64748B';
            }
        }

        function playBeep() {
            try {
                const ctx = new (window.AudioContext || window.webkitAudioContext)();
                const osc = ctx.createOscillator();
                const gain = ctx.createGain();
                osc.type = 'sine';
                osc.frequency.setValueAtTime(880, ctx.currentTime);
                gain.gain.setValueAtTime(0.08, ctx.currentTime);
                osc.connect(gain);
                gain.connect(ctx.destination);
                osc.start();
                osc.stop(ctx.currentTime + 0.35);
            } catch (e) {}
        }

        function toggleTimer() {
            const btn = document.getElementById('startPauseBtn');
            if (running) {
                clearInterval(intervalId);
                intervalId = null;
                running = false;
                btn.textContent = '▶ 재개';
                btn.style.background = '#1E3A8A';
            } else {
                if (remaining === 0) {
                    remaining = totalSeconds;
                }
                running = true;
                btn.textContent = '⏸ 일시정지';
                btn.style.background = '#D97706';
                intervalId = setInterval(() => {
                    if (remaining > 0) {
                        remaining -= 1;
                        updateUI();
                        if (remaining === 0) {
                            clearInterval(intervalId);
                            intervalId = null;
                            running = false;
                            btn.textContent = '▶ 시작';
                            btn.style.background = '#1E3A8A';
                            playBeep();
                        }
                    }
                }, 1000);
            }
            updateUI();
        }

        function resetTimer() {
            clearInterval(intervalId);
            intervalId = null;
            running = false;
            remaining = totalSeconds;
            const btn = document.getElementById('startPauseBtn');
            btn.textContent = '▶ 시작';
            btn.style.background = '#1E3A8A';
            updateUI();
        }

        function changePreset() {
            const val = parseInt(document.getElementById('presetSelect').value, 10);
            totalSeconds = val;
            resetTimer();
        }

        updateUI();
    </script>
    """
    components.html(timer_html, height=156)


def build_radar_chart(category_scores: Dict[str, int]) -> go.Figure:
    """5개 역량 점수 기반 Plotly 레이더 차트를 생성합니다."""
    labels = list(category_scores.keys())
    values = list(category_scores.values())
    # 폐곡선을 위해 첫 항목 복제
    closed_labels = labels + [labels[0]]
    closed_values = values + [values[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=closed_values,
            theta=closed_labels,
            fill="toself",
            fillcolor="rgba(37, 99, 235, 0.22)",
            line=dict(color="#1E3A8A", width=2.5),
            marker=dict(size=6, color="#1E3A8A"),
            name="취득 점수",
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="#F8FAFC",
            radialaxis=dict(
                visible=True,
                range=[0, 20],
                tickvals=[5, 10, 15, 20],
                tickfont=dict(size=10, color="#64748B"),
                gridcolor="#CBD5E1",
            ),
            angularaxis=dict(
                tickfont=dict(size=11, color="#1E293B"),
                gridcolor="#E2E8F0",
            ),
        ),
        showlegend=False,
        margin=dict(l=48, r=48, t=28, b=28),
        height=275,
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_markdown_report(
    question: Dict[str, Any], user_answer: str, eval_res: Dict[str, Any]
) -> str:
    """학습 기록용 마크다운 진단 리포트 문자열을 생성합니다."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    sub_qs = "\n".join(f"- {q}" for q in question.get("sub_questions", []))
    strengths = "\n".join(f"- {s}" for s in eval_res.get("strengths", []))
    gaps = "\n".join(f"- {w}" for w in eval_res.get("weaknesses_and_gaps", []))
    keywords = ", ".join(eval_res.get("missing_keywords", [])) or "없음"
    suggestions_md = ""
    for idx, item in enumerate(eval_res.get("actionable_suggestions", []), start=1):
        suggestions_md += (
            f"### {idx}. {item.get('title', '')}\n"
            f"- **현재 보완점**: {item.get('current_issue', '')}\n"
            f"- **수정 전략**: {item.get('improvement_tip', '')}\n\n"
        )

    return f"""# PassTeacher 2026 임용 심층면접 AI 진단 리포트
- **생성 일시**: {now_str}
- **교육청 / 주제**: {question.get('office', '')} / {question.get('topic', '')} ({question.get('question_type', '')})
- **종합 점수**: **{eval_res.get('score', 0)}점 / 100점** ({eval_res.get('rubric_title', '')})
- **총평**: {eval_res.get('one_line_summary', '')}

---

## 1. 출제 문항
**{question.get('title', '')}**

> {question.get('scenario', '')}

{sub_qs}

---

## 2. 잘한 점 (Strengths)
{strengths}

## 3. 부족한 점 및 갭 분석 (Weaknesses & Gaps)
{gaps}

- **누락된 필수 키워드/시책 용어**: {keywords}

## 4. Level 5 도약 수정 제안
{suggestions_md}

---

## 5. 나의 기존 답변
{user_answer}

---

## 6. AI 재작성 Level 5 모범 답안
{eval_res.get('level5_model_answer', '')}
"""


# ---------------------------------------------------------------------------
# 상태 초기화 및 예약 업데이트 반영
# ---------------------------------------------------------------------------
init_session_state()
apply_pending_answer_text()

# ---------------------------------------------------------------------------
# 사이드바 (API 키, 교육청, 주제, 문항 출제)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎓 PassTeacher 2026")
    st.caption("예비 교사 임용 2차 심층면접 AI 튜터")
    st.divider()

    # 1. Gemini API 키 연동
    st.markdown("### 🔑 Gemini API 설정")
    api_key, key_source = resolve_api_key()
    if key_source == "secrets":
        st.success("✅ `st.secrets` API 키 자동 연동됨")
    elif key_source == "env":
        st.success("✅ `.env` 환경변수 API 키 연동됨")
    else:
        manual_input = st.text_input(
            "Gemini API Key 입력",
            value=st.session_state.get("manual_api_key", ""),
            type="password",
            placeholder="AIzaSy...",
            help="Google AI Studio에서 발급받은 Gemini API 키를 입력하세요.",
        )
        if manual_input != st.session_state.get("manual_api_key", ""):
            st.session_state["manual_api_key"] = manual_input
            api_key, key_source = resolve_api_key()

        if key_source == "manual":
            st.info("🔐 입력된 API 키로 연결 준비 완료")
        else:
            st.warning("⚠️ 문항 출제 및 AI 평가를 위해 API 키를 입력해 주세요.")

    selected_model = st.selectbox(
        "AI 엔진 모델",
        options=AVAILABLE_MODELS,
        index=0,
        help="빠른 연습은 gemini-1.5-flash, 심층 평가는 gemini-1.5-pro를 권장합니다.",
    )

    st.divider()

    # 2. 시·도교육청 & 주제 & 문항 유형 선택
    st.markdown("### 🎯 출제 조건 설정")
    selected_office = st.selectbox(
        "시·도교육청 선택",
        options=list(EDUCATION_OFFICES.keys()),
        index=0,
    )
    selected_topic = st.selectbox(
        "면접 주제 선택",
        options=list(INTERVIEW_TOPICS.keys()),
        index=0,
    )
    selected_q_type = st.selectbox(
        "문항 유형",
        options=QUESTION_TYPES,
        index=0,
    )

    generate_clicked = st.button(
        "🎲 신규 면접 문항 출제",
        type="primary",
        use_container_width=True,
    )

    if generate_clicked:
        if not api_key:
            st.error("사이드바 상단에 Gemini API 키를 먼저 입력해 주세요.")
        else:
            with st.spinner("2026 교육청 시책 기반 심층면접 문항을 생성 중입니다..."):
                try:
                    new_q = generate_interview_question(
                        api_key=api_key,
                        office=selected_office,
                        topic=selected_topic,
                        question_type=selected_q_type,
                        model_name=selected_model,
                    )
                    st.session_state["current_question"] = new_q
                    st.session_state["is_sample_question"] = False
                    st.session_state["evaluation_result"] = None
                    st.session_state["chk_step1"] = False
                    st.session_state["chk_step2"] = False
                    st.session_state["chk_step3"] = False
                    st.session_state["chk_step4"] = False
                    st.toast("신규 심층면접 문항이 출제되었습니다!", icon="🎲")
                except GeminiEngineError as err:
                    st.error(str(err))

    st.divider()

    # 3. 선택 교육청 2026 핵심 시책 요약
    office_meta = EDUCATION_OFFICES[selected_office]
    with st.expander(f"📌 {selected_office} 2026 핵심 시책", expanded=False):
        st.markdown(f"**비전:** {office_meta['vision']}")
        for policy in office_meta["key_policies"]:
            st.markdown(f"- {policy}")

    with st.expander("📊 5단계 루브릭 기준표", expanded=False):
        for lvl in range(5, 0, -1):
            meta = RUBRIC_LEVELS[lvl]
            st.markdown(f"**{meta['name']}** ({meta['score_range']})")
            st.caption(meta["criteria"])


# ---------------------------------------------------------------------------
# 상단 히어로 헤더
# ---------------------------------------------------------------------------
q_data = st.session_state["current_question"]
q_office = q_data.get("office", selected_office)
q_topic = q_data.get("topic", selected_topic)
q_type = q_data.get("question_type", "구상형")

st.markdown(
    f"""
<div class="hero-banner">
    <div class="hero-title">🎓 PassTeacher 2026: 예비 교사 임용면접 AI 튜터</div>
    <p class="hero-subtitle">
        2026학년도 예비 교사 임용 2차 심층면접 완전 가이드라인 기반 · 시·도교육청 시책 맞춤형 실전 연습 및 5단계 루브릭 AI 정밀 진단
    </p>
    <div class="hero-meta-row">
        <span class="hero-pill">🏛️ 응시 교육청: {html.escape(selected_office)}</span>
        <span class="hero-pill">📚 집중 주제: {html.escape(selected_topic)}</span>
        <span class="hero-pill">🤖 AI 엔진: {html.escape(selected_model)}</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 메인 2분할 레이아웃 (좌: 면접 문항 & 가이드 / 우: 학생 답변 입력)
# ---------------------------------------------------------------------------
left_col, right_col = st.columns([5, 5], gap="large")

with left_col:
    # 1) 출제 문항 카드
    sample_badge = (
        '<span class="badge-slate">기본 예시 문항</span>'
        if st.session_state.get("is_sample_question", False)
        else '<span class="badge-navy">AI 신규 출제</span>'
    )
    sub_q_html = "".join(
        f'<div class="subq-item">{html.escape(str(sq))}</div>'
        for sq in q_data.get("sub_questions", [])
    )

    st.markdown(
        f"""
    <div class="edu-card">
        <div class="edu-card-header">📋 출제 문항 카드</div>
        <div class="badge-row">
            {sample_badge}
            <span class="badge-navy">{html.escape(str(q_office))}</span>
            <span class="badge-blue">{html.escape(str(q_topic))}</span>
            <span class="badge-slate">{html.escape(str(q_type))} · {html.escape(str(q_data.get('recommended_time', '10분')))}</span>
        </div>
        <div style="font-size:1.05rem; font-weight:700; color:#0F172A; margin-bottom:0.65rem;">
            {html.escape(str(q_data.get('title', '')))}
        </div>
        <div class="scenario-box">
            {html.escape(str(q_data.get('scenario', '')))}
        </div>
        {sub_q_html}
    </div>
    """,
        unsafe_allow_html=True,
    )

    if q_data.get("evaluation_focus"):
        with st.expander("🔍 출제 의도 및 핵심 채점 포인트 보기", expanded=False):
            for focus in q_data["evaluation_focus"]:
                st.markdown(f"- {focus}")

    # 2) 4단 답변 구조화 체크리스트
    checked_count = sum(
        [
            bool(st.session_state["chk_step1"]),
            bool(st.session_state["chk_step2"]),
            bool(st.session_state["chk_step3"]),
            bool(st.session_state["chk_step4"]),
        ]
    )
    st.markdown(
        f"""
    <div class="edu-card" style="margin-bottom:0.6rem;">
        <div class="edu-card-header">🧭 4단 답변 구조화 체크리스트 ({checked_count}/4 완료)</div>
    </div>
    """,
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.checkbox(
            "**1단. 핵심 결론 (두괄식)** — 질문 의도에 맞춘 명확한 교육적 입장 우선 선언",
            key="chk_step1",
        )
        st.checkbox(
            "**2단. 교육적 원칙 및 원인 분석** — 학생 관찰·맥락 기반 원인 진단 및 법령·시책 연계",
            key="chk_step2",
        )
        st.checkbox(
            "**3단. 구체적 실천 방안** — 수업/학급 · 시스템/상담(Wee/맞춤통합) · 공동체 협력",
            key="chk_step3",
        )
        st.checkbox(
            "**4단. 기대효과 및 교사로서의 다짐** — 학생의 긍정적 변화 및 예비 교사의 사명감 마무리",
            key="chk_step4",
        )

    # 3) 10분 카운트다운 타이머
    render_countdown_timer()


with right_col:
    st.markdown(
        """
    <div class="edu-card" style="margin-bottom:0.65rem;">
        <div class="edu-card-header">🎙️ 예비 교사 답변 입력 및 AI 평가 요청</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    tab_text, tab_audio = st.tabs(["✍️ 텍스트 입력", "🎙️ 오디오/음성 입력"])

    with tab_text:
        user_answer_val = st.text_area(
            "답변 작성 영역",
            key="answer_text",
            height=330,
            placeholder=(
                "왼쪽의 4단 답변 구조화 체크리스트를 참고하여 구술하듯 답변을 작성해 주세요.\n\n"
                "예) 첫째, 위 상황에서 교사로서 가장 우선해야 할 조치는..."
            ),
            label_visibility="collapsed",
        )
        stats = calc_text_stats(user_answer_val)
        st.markdown(
            f"""
        <div class="stat-strip">
            <span>📝 글자 수(공백 포함): <strong>{stats['with_spaces']:,}자</strong> · (공백 제외: <strong>{stats['without_spaces']:,}자</strong>)</span>
            <span>🗣️ 예상 구술 시간: <strong>{stats['time_label']}</strong></span>
        </div>
        """,
            unsafe_allow_html=True,
        )

        btn_c1, btn_c2 = st.columns(2)
        with btn_c1:
            st.button(
                "📝 예시 답변으로 체험하기",
                use_container_width=True,
                on_click=cb_load_sample_answer,
            )
        with btn_c2:
            st.button(
                "🗑️ 답변 내용 비우기",
                use_container_width=True,
                on_click=cb_clear_answer,
            )

    with tab_audio:
        st.info(
            "마이크 버튼을 눌러 실제 면접처럼 말하면 **Gemini 음성 인식(STT)**이 자동으로 텍스트로 변환하여 답변 입력창에 채워줍니다."
        )

        stt_mode = st.radio(
            "변환 텍스트 반영 방식",
            options=["기존 답변에 이어 붙이기", "기존 답변 새로 덮어쓰기"],
            horizontal=True,
        )

        recorded_bytes: bytes | None = None
        if HAS_AUDIO_RECORDER:
            recorded_bytes = audio_recorder(
                text="클릭하여 녹음 시작 / 다시 클릭하여 중지",
                recording_color="#DC2626",
                neutral_color="#1E3A8A",
                icon_name="microphone",
                icon_size="2x",
                pause_threshold=4.0,
            )
        elif hasattr(st, "audio_input"):
            audio_file = st.audio_input("음성 답변 녹음")
            if audio_file is not None:
                recorded_bytes = audio_file.getvalue()
        else:
            st.warning(
                "`audio-recorder-streamlit` 패키지가 설치되지 않았습니다. `requirements.txt`를 확인해 주세요."
            )

        if recorded_bytes:
            st.audio(recorded_bytes, format="audio/wav")
            audio_hash = hashlib.md5(recorded_bytes).hexdigest()

            col_stt1, col_stt2 = st.columns([3, 2])
            with col_stt1:
                auto_stt = st.checkbox("녹음 완료 시 자동 텍스트 변환", value=True)
            with col_stt2:
                manual_stt_btn = st.button(
                    "🔄 지금 텍스트로 변환", use_container_width=True
                )

            should_transcribe = manual_stt_btn or (
                auto_stt and audio_hash != st.session_state.get("last_audio_hash", "")
            )

            if should_transcribe:
                if not api_key:
                    st.error("음성 인식을 실행하려면 사이드바에 Gemini API 키를 입력해야 합니다.")
                else:
                    with st.spinner("녹음된 음성을 한국어 텍스트로 변환 중입니다..."):
                        try:
                            transcribed = transcribe_audio_answer(
                                api_key=api_key,
                                audio_bytes=recorded_bytes,
                                mime_type="audio/wav",
                                model_name=selected_model,
                            )
                            st.session_state["last_audio_hash"] = audio_hash
                            st.session_state["last_stt_text"] = transcribed

                            if transcribed:
                                current_txt = st.session_state.get("answer_text", "").strip()
                                if (
                                    stt_mode == "기존 답변에 이어 붙이기"
                                    and current_txt
                                ):
                                    combined = f"{current_txt}\n\n{transcribed}"
                                else:
                                    combined = transcribed
                                st.session_state["pending_answer_text"] = combined
                                st.toast("음성이 텍스트 입력창에 반영되었습니다!", icon="🎙️")
                                st.rerun()
                            else:
                                st.warning("음성이 명확하게 인식되지 않았습니다. 마이크 가까이에서 다시 녹음해 주세요.")
                        except GeminiEngineError as err:
                            st.error(str(err))

        if st.session_state.get("last_stt_text"):
            st.markdown("**최근 음성 인식 결과 미리보기:**")
            st.success(st.session_state["last_stt_text"])

    st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)

    # 평가 실행 버튼
    evaluate_clicked = st.button(
        "✨ 5단계 루브릭 AI 평가하기",
        type="primary",
        use_container_width=True,
    )

    if evaluate_clicked:
        current_ans = st.session_state.get("answer_text", "").strip()
        if not api_key:
            st.error("평가를 실행하려면 사이드바에 Gemini API 키를 입력해 주세요.")
        elif len(current_ans) < 10:
            st.warning("최소 10자 이상의 답변을 작성하거나 음성으로 입력한 뒤 평가를 진행해 주세요.")
        else:
            with st.spinner("수석 채점위원 AI가 5단계 루브릭과 교육청 시책 기준으로 정밀 진단 중입니다..."):
                try:
                    eval_result = evaluate_interview_answer(
                        api_key=api_key,
                        office=q_office,
                        topic=q_topic,
                        question_data=q_data,
                        user_answer=current_ans,
                        model_name=selected_model,
                    )
                    st.session_state["evaluation_result"] = eval_result
                    st.session_state["evaluated_answer_snapshot"] = current_ans
                    st.session_state["evaluated_question_snapshot"] = q_data.copy()
                    st.toast("5단계 루브릭 AI 심층 진단이 완료되었습니다!", icon="📊")
                except GeminiEngineError as err:
                    st.error(str(err))


# ---------------------------------------------------------------------------
# 하단 화면 (📊 AI 심층 진단 대시보드)
# ---------------------------------------------------------------------------
eval_res: Dict[str, Any] | None = st.session_state.get("evaluation_result")

if eval_res:
    st.markdown("---")
    st.markdown("## 📊 AI 심층 진단 대시보드")

    level_num = int(eval_res.get("rubric_level", 3))
    level_meta = RUBRIC_LEVELS.get(level_num, RUBRIC_LEVELS[3])
    score_val = int(eval_res.get("score", 0))
    cat_scores: Dict[str, int] = eval_res.get("category_scores", {})

    # 1. 종합 평가 요약 (점수/등급 배지 + 레이더 차트 + 세부 점수표)
    sum_col1, sum_col2, sum_col3 = st.columns([4, 4, 4], gap="medium")

    with sum_col1:
        st.markdown(
            f"""
        <div class="score-hero-card">
            <div style="font-size:0.9rem; font-weight:700; color:#64748B;">종합 진단 점수</div>
            <div class="score-number" style="color:{level_meta['color']};">
                {score_val}<span style="font-size:1.3rem; color:#94A3B8;"> / 100</span>
            </div>
            <div class="rubric-pill" style="
                color:{level_meta['color']};
                background-color:{level_meta['bg_color']};
                border:1px solid {level_meta['border_color']};
            ">
                {html.escape(level_meta['name'])}
            </div>
            <p style="font-size:0.88rem; color:#334155; line-height:1.5; margin:0.4rem 0 0.7rem 0;">
                {html.escape(eval_res.get('one_line_summary', ''))}
            </p>
            <div style="
                font-size:0.78rem; color:#475569; background:#F8FAFC;
                border-radius:8px; padding:0.55rem 0.7rem; text-align:left; line-height:1.45;
            ">
                <strong>등급 기준:</strong> {html.escape(level_meta['criteria'])}
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with sum_col2:
        with st.container(border=True):
            st.markdown("**🕸️ 5대 역량 밸런스 분석 (20점 만점)**")
            if cat_scores:
                fig = build_radar_chart(cat_scores)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with sum_col3:
        with st.container(border=True):
            st.markdown("**📑 영역별 세부 점수표**")
            if cat_scores:
                df_scores = pd.DataFrame(
                    [
                        {
                            "평가 영역": k,
                            "점수": f"{v} / 20",
                            "달성률": f"{round((v / 20) * 100)}%",
                        }
                        for k, v in cat_scores.items()
                    ]
                )
                st.dataframe(
                    df_scores,
                    use_container_width=True,
                    hide_index=True,
                    height=245,
                )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # 2. 잘한 점 (Strengths) & 부족한 점 및 갭 분석 (Weaknesses & Gaps)
    fb_col1, fb_col2 = st.columns(2, gap="medium")

    with fb_col1:
        strengths_list: List[str] = eval_res.get("strengths", [])
        strengths_html = "".join(
            f"<li style='margin-bottom:0.45rem;'>{html.escape(s)}</li>"
            for s in strengths_list
        ) or "<li>강점 분석 내용이 없습니다.</li>"

        st.markdown(
            f"""
        <div class="feedback-box-green">
            <div style="font-size:1.05rem; font-weight:700; color:#15803D; margin-bottom:0.65rem;">
                ✅ 잘한 점 (Strengths)
            </div>
            <ul style="margin:0; padding-left:1.2rem; color:#1E293B; font-size:0.92rem; line-height:1.6;">
                {strengths_html}
            </ul>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with fb_col2:
        gaps_list: List[str] = eval_res.get("weaknesses_and_gaps", [])
        gaps_html = "".join(
            f"<li style='margin-bottom:0.45rem;'>{html.escape(w)}</li>"
            for w in gaps_list
        ) or "<li>감점 요인이 발견되지 않았습니다.</li>"

        missing_kw: List[str] = eval_res.get("missing_keywords", [])
        kw_html = "".join(
            f'<span class="keyword-tag"># {html.escape(k)}</span>'
            for k in missing_kw
        ) or '<span style="font-size:0.85rem; color:#059669;">누락된 필수 키워드 없음</span>'

        st.markdown(
            f"""
        <div class="feedback-box-amber">
            <div style="font-size:1.05rem; font-weight:700; color:#B45309; margin-bottom:0.65rem;">
                ⚠️ 부족한 점 및 갭 분석 (Weaknesses & Gaps)
            </div>
            <ul style="margin:0 0 0.85rem 0; padding-left:1.2rem; color:#1E293B; font-size:0.92rem; line-height:1.6;">
                {gaps_html}
            </ul>
            <div style="font-size:0.84rem; font-weight:700; color:#92400E; margin-bottom:0.35rem;">
                🏷️ 보완이 필요한 필수 키워드 · 시책 용어
            </div>
            <div>{kw_html}</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # 3. 고득점 수정 제안 (Actionable Suggestions - 3가지)
    st.markdown("### 💡 Level 5 도약을 위한 고득점 수정 제안 (Actionable Suggestions)")
    suggestions = eval_res.get("actionable_suggestions", [])
    if suggestions:
        for idx, item in enumerate(suggestions, start=1):
            title = html.escape(str(item.get("title", f"보완 제안 {idx}")))
            issue = html.escape(str(item.get("current_issue", "")))
            tip = html.escape(str(item.get("improvement_tip", "")))
            st.markdown(
                f"""
            <div class="suggestion-card">
                <div style="font-size:0.98rem; font-weight:700; color:#1E3A8A; margin-bottom:0.35rem;">
                    {idx}. {title}
                </div>
                <div style="font-size:0.88rem; color:#64748B; margin-bottom:0.3rem;">
                    <strong>현재 진단:</strong> {issue}
                </div>
                <div style="font-size:0.92rem; color:#0F172A; line-height:1.55;">
                    <strong>✨ 수정 가이드:</strong> {tip}
                </div>
            </div>
            """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

    # 4. Level 5 모범 답안 비교 (Side-by-Side)
    st.markdown("### 🏆 Level 5 모범 답안 비교 (Side-by-Side)")
    user_snap = st.session_state.get("evaluated_answer_snapshot", "")
    model_ans = eval_res.get("level5_model_answer", "")

    u_stats = calc_text_stats(user_snap)
    m_stats = calc_text_stats(model_ans)

    cmp_col1, cmp_col2 = st.columns(2, gap="medium")
    with cmp_col1:
        st.markdown(
            f"**🧑‍🏫 나의 기존 답변** "
            f"<span style='font-size:0.82rem; color:#64748B;'>({u_stats['with_spaces']}자 · {u_stats['time_label']})</span>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="compare-box-user">{html.escape(user_snap)}</div>',
            unsafe_allow_html=True,
        )

    with cmp_col2:
        st.markdown(
            f"**🏆 AI 재작성 Level 5 모범 답안** "
            f"<span style='font-size:0.82rem; color:#1E3A8A;'>({m_stats['with_spaces']}자 · {m_stats['time_label']})</span>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="compare-box-model">{html.escape(model_ans)}</div>',
            unsafe_allow_html=True,
        )

    # 5. 진단 리포트 다운로드
    q_snap = st.session_state.get("evaluated_question_snapshot") or q_data
    report_md = build_markdown_report(q_snap, user_snap, eval_res)
    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    st.download_button(
        label="📥 AI 심층 진단 리포트 다운로드 (.md)",
        data=report_md.encode("utf-8"),
        file_name=f"PassTeacher2026_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
        mime="text/markdown",
        use_container_width=False,
    )
