"""
PassTeacher 2026: Google Gemini API 연동 엔진 모듈
- 심층면접 문항 생성
- 5단계 루브릭 기반 AI 답변 평가 및 Level 5 모범 답안 재작성
- 음성 답변(WAV) -> 한국어 텍스트 변환 (Gemini Multimodal STT)
"""

import json
import re
from typing import Any, Dict, List, Optional

import google.generativeai as genai
from google.api_core import exceptions as google_exceptions

from prompt_templates import (
    RUBRIC_LEVELS,
    SYSTEM_INSTRUCTION_EVALUATOR,
    SYSTEM_INSTRUCTION_INTERVIEWER,
    build_evaluation_prompt,
    build_question_generation_prompt,
)

AVAILABLE_MODELS: List[str] = [
    "gemini-1.5-flash",
    "gemini-1.5-pro",
    "gemini-2.0-flash",
    "gemini-2.5-flash",
]

FALLBACK_MODELS: List[str] = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
]


class GeminiEngineError(Exception):
    """Gemini API 호출 및 파싱 과정에서 발생하는 사용자 친화적 예외."""


def _extract_json(raw_text: str) -> Dict[str, Any]:
    """모델 응답 문자열에서 JSON 객체를 안전하게 추출합니다."""
    if not raw_text or not raw_text.strip():
        raise GeminiEngineError("AI 모델이 빈 응답을 반환했습니다. 다시 시도해 주세요.")

    cleaned = raw_text.strip()

    # 마크다운 코드 펜스 제거
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        # 첫 '{' 부터 마지막 '}' 까지 추출
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise GeminiEngineError(
            f"AI 응답을 구조화된 데이터(JSON)로 변환하는 데 실패했습니다. 다시 시도해 주세요. ({exc})"
        ) from exc

    if not isinstance(parsed, dict):
        raise GeminiEngineError("AI 응답 형식이 올바르지 않습니다(JSON 객체 아님).")

    return parsed


def _call_gemini(
    api_key: str,
    model_name: str,
    contents: Any,
    system_instruction: Optional[str] = None,
    response_mime_type: Optional[str] = None,
    temperature: float = 0.4,
) -> str:
    """Gemini API를 호출하고, 모델 미지원(404) 시 대체 모델로 자동 재시도합니다."""
    if not api_key or not api_key.strip():
        raise GeminiEngineError(
            "Gemini API 키가 입력되지 않았습니다. 사이드바에 API 키를 입력해 주세요."
        )

    genai.configure(api_key=api_key.strip())

    gen_config_kwargs: Dict[str, Any] = {"temperature": temperature}
    if response_mime_type:
        gen_config_kwargs["response_mime_type"] = response_mime_type
    generation_config = genai.GenerationConfig(**gen_config_kwargs)

    candidate_models = [model_name] + [m for m in FALLBACK_MODELS if m != model_name]
    last_not_found_error: Optional[Exception] = None

    for idx, candidate in enumerate(candidate_models):
        try:
            model_kwargs: Dict[str, Any] = {"model_name": candidate}
            if system_instruction:
                model_kwargs["system_instruction"] = system_instruction

            model = genai.GenerativeModel(**model_kwargs)
            response = model.generate_content(
                contents, generation_config=generation_config
            )

            text = getattr(response, "text", None)
            if not text:
                raise GeminiEngineError(
                    "안전 필터 또는 일시적 오류로 AI 응답 텍스트를 받지 못했습니다."
                )
            return text

        except google_exceptions.NotFound as exc:
            last_not_found_error = exc
            if idx < len(candidate_models) - 1:
                continue
        except (
            google_exceptions.PermissionDenied,
            google_exceptions.Unauthenticated,
        ) as exc:
            raise GeminiEngineError(
                "Gemini API 키 인증에 실패했습니다. 유효한 API 키인지 확인해 주세요."
            ) from exc
        except google_exceptions.ResourceExhausted as exc:
            raise GeminiEngineError(
                "API 호출 할당량(Rate Limit/Quota)을 초과했습니다. 잠시 후 다시 시도하거나 다른 모델을 선택해 주세요."
            ) from exc
        except google_exceptions.InvalidArgument as exc:
            msg = str(exc)
            if "API key" in msg or "API_KEY_INVALID" in msg:
                raise GeminiEngineError(
                    "유효하지 않은 Gemini API 키입니다. 키 값을 다시 확인해 주세요."
                ) from exc
            raise GeminiEngineError(f"요청 파라미터 오류: {msg}") from exc
        except GeminiEngineError:
            raise
        except Exception as exc:
            raise GeminiEngineError(
                f"Gemini API 통신 중 오류가 발생했습니다: {exc}"
            ) from exc

    raise GeminiEngineError(
        f"선택한 모델({model_name}) 및 대체 모델을 사용할 수 없습니다: {last_not_found_error}"
    )


def generate_interview_question(
    api_key: str,
    office: str,
    topic: str,
    question_type: str,
    model_name: str = "gemini-1.5-flash",
) -> Dict[str, Any]:
    """시·도교육청과 주제에 맞춘 2026 임용 2차 심층면접 문항을 생성합니다."""
    prompt = build_question_generation_prompt(office, topic, question_type)
    raw_text = _call_gemini(
        api_key=api_key,
        model_name=model_name,
        contents=prompt,
        system_instruction=SYSTEM_INSTRUCTION_INTERVIEWER,
        response_mime_type="application/json",
        temperature=0.75,
    )
    data = _extract_json(raw_text)

    # 필수 필드 보정
    return {
        "office": data.get("office", office),
        "topic": data.get("topic", topic),
        "question_type": data.get("question_type", "구상형"),
        "title": data.get("title", f"[{office}] {topic} 심층면접 문항"),
        "scenario": data.get("scenario", ""),
        "sub_questions": data.get("sub_questions", [])
        if isinstance(data.get("sub_questions"), list)
        else [str(data.get("sub_questions", ""))],
        "evaluation_focus": data.get("evaluation_focus", [])
        if isinstance(data.get("evaluation_focus"), list)
        else [],
        "recommended_time": data.get("recommended_time", "구상 10분 / 답변 10분"),
    }


def _score_to_level(score: int) -> int:
    if score >= 90:
        return 5
    if score >= 75:
        return 4
    if score >= 60:
        return 3
    if score >= 40:
        return 2
    return 1


def evaluate_interview_answer(
    api_key: str,
    office: str,
    topic: str,
    question_data: Dict[str, Any],
    user_answer: str,
    model_name: str = "gemini-1.5-flash",
) -> Dict[str, Any]:
    """수험생 답변을 5단계 루브릭으로 평가하고 Level 5 모범 답안을 생성합니다."""
    if not user_answer or len(user_answer.strip()) < 10:
        raise GeminiEngineError(
            "답변 내용이 너무 짧습니다. 최소 10자 이상의 답변을 입력한 후 평가해 주세요."
        )

    prompt = build_evaluation_prompt(office, topic, question_data, user_answer)
    raw_text = _call_gemini(
        api_key=api_key,
        model_name=model_name,
        contents=prompt,
        system_instruction=SYSTEM_INSTRUCTION_EVALUATOR,
        response_mime_type="application/json",
        temperature=0.3,
    )
    data = _extract_json(raw_text)

    # 점수 및 루브릭 레벨 일관성 보정
    try:
        score = int(round(float(data.get("score", 65))))
    except (TypeError, ValueError):
        score = 65
    score = max(0, min(100, score))

    rubric_level = _score_to_level(score)
    level_meta = RUBRIC_LEVELS[rubric_level]

    default_categories = {
        "결론 및 구조화(4단 구조)": round(score * 0.2),
        "원인 분석 및 교직관": round(score * 0.2),
        "현장 실천 방안(다각성)": round(score * 0.2),
        "전문 용어 및 법·절차 준수": round(score * 0.2),
        "시·도교육청 시책 연계": score - 4 * round(score * 0.2),
    }
    raw_categories = data.get("category_scores")
    if isinstance(raw_categories, dict) and raw_categories:
        category_scores = {}
        for k, v in raw_categories.items():
            try:
                category_scores[str(k)] = max(0, min(20, int(round(float(v)))))
            except (TypeError, ValueError):
                category_scores[str(k)] = 12
    else:
        category_scores = default_categories

    suggestions = data.get("actionable_suggestions", [])
    normalized_suggestions: List[Dict[str, str]] = []
    if isinstance(suggestions, list):
        for idx, item in enumerate(suggestions[:3], start=1):
            if isinstance(item, dict):
                normalized_suggestions.append(
                    {
                        "title": str(item.get("title", f"보완 제안 {idx}")),
                        "current_issue": str(item.get("current_issue", "")),
                        "improvement_tip": str(item.get("improvement_tip", "")),
                    }
                )
            else:
                normalized_suggestions.append(
                    {
                        "title": f"보완 제안 {idx}",
                        "current_issue": "",
                        "improvement_tip": str(item),
                    }
                )

    return {
        "score": score,
        "rubric_level": rubric_level,
        "rubric_title": level_meta["name"],
        "one_line_summary": str(data.get("one_line_summary", "")),
        "category_scores": category_scores,
        "strengths": [str(x) for x in data.get("strengths", [])]
        if isinstance(data.get("strengths"), list)
        else [],
        "weaknesses_and_gaps": [str(x) for x in data.get("weaknesses_and_gaps", [])]
        if isinstance(data.get("weaknesses_and_gaps"), list)
        else [],
        "missing_keywords": [str(x) for x in data.get("missing_keywords", [])]
        if isinstance(data.get("missing_keywords"), list)
        else [],
        "actionable_suggestions": normalized_suggestions,
        "level5_model_answer": str(data.get("level5_model_answer", "")),
    }


def transcribe_audio_answer(
    api_key: str,
    audio_bytes: bytes,
    mime_type: str = "audio/wav",
    model_name: str = "gemini-1.5-flash",
) -> str:
    """녹음된 음성(bytes)을 Gemini 멀티모달 기능으로 한국어 텍스트로 전사(STT)합니다."""
    if not audio_bytes:
        raise GeminiEngineError("녹음된 오디오 데이터가 없습니다.")

    stt_prompt = (
        "당신은 한국어 교육 면접 음성 전사(STT) 전문가입니다. "
        "첨부된 오디오는 예비 교사가 임용 2차 심층면접 연습을 하며 말한 한국어 답변입니다. "
        "발화된 내용을 의미와 문맥(교육학 용어, 시·도교육청 시책 용어 등)에 맞게 자연스러운 한국어 문장으로 정확히 받아 적어 주세요. "
        "불필요한 설명이나 머리말 없이 전사된 한국어 텍스트만 출력하세요. "
        "만약 음성이 들리지 않거나 잡음만 있다면 빈 문자열만 출력하세요."
    )

    audio_part = {"mime_type": mime_type, "data": audio_bytes}
    text = _call_gemini(
        api_key=api_key,
        model_name=model_name,
        contents=[stt_prompt, audio_part],
        temperature=0.1,
    )
    return text.strip()
