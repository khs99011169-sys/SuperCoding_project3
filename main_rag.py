import sys
import os

# 🚨 윈도우 인코딩 에러 완벽 차단 3단 콤보! (앞문, 뒷문, 환경변수 모두 강제 설정)
os.environ["PYTHONUTF8"] = "1"
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

import sqlite3
import chromadb
import json
import gradio as gr
from langchain_huggingface import HuggingFaceEmbeddings
from openai import OpenAI

# 1. API 키 설정
# 🚨 주의: 테스트용입니다. 깃허브에 올리실 때는 반드시 키를 지우거나 .env 방식으로 변경하세요!
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# 2. 임베딩 모델 준비
print("Searching for Vector DB and Models...") # 터미널 출력은 영어로만 안전하게!
embedding_model = HuggingFaceEmbeddings(
    model_name="Qwen/Qwen3-Embedding-0.6B",
    encode_kwargs={'normalize_embeddings': True}
)

# 3. 데이터베이스 연결 (Vector DB & SQLite)
chroma_client = chromadb.PersistentClient(path="./chroma_db_qwen")
collections = chroma_client.list_collections()
if not collections:
    print("Error: ChromaDB Collection not found.")
    exit()
collection = chroma_client.get_collection(name=collections[0].name)

# 🚨 핵심 버그 수정: Gradio의 멀티 스레드 환경에서도 DB를 읽을 수 있도록 허가증 추가!
sqlite_conn = sqlite3.connect('dashcam_rag.db', check_same_thread=False)
cursor = sqlite_conn.cursor()


# --- [기능 함수 정의] ---

def get_bom_from_sql(model_name):
    """SQL 창고에서 특정 블랙박스 모델의 전체 부품(BOM) 목록을 가져옵니다."""
    cursor.execute("""
        SELECT image_sensor, processor, memory, imu, gps, wifi_module, power, rtc 
        FROM bom_table 
        WHERE model_name = ? COLLATE NOCASE
    """, (model_name,))
    row = cursor.fetchone()
    if row:
        return {
            "image_sensor": row[0], "processor": row[1], "memory": row[2],
            "imu": row[3], "gps": row[4], "wifi_module": row[5],
            "power": row[6], "rtc": row[7]
        }
    return None

def search_spec_from_vector_db(component_name):
    """Vector DB 창고에서 '정확한 부품명'으로 스펙 문서를 검색합니다."""
    query_vector = embedding_model.embed_query(f"{component_name} specifications and features")
    results = collection.query(query_embeddings=[query_vector], n_results=2)
    context = ""
    for content in results['documents'][0]:
        context += f"- {content}\n"
    return context

def extract_search_keywords(user_question):
    """질문을 분석해서 모델명과 궁금해하는 부품 종류를 JSON으로 추출합니다."""
    prompt = f"""
    사용자의 질문에서 다음 두 가지 정보를 추출해 JSON 형식으로 반환해줘.
    1. model_name: 블랙박스 모델명 (예: QXD8000, 없으면 "")
    2. target_component: 스펙이나 정보를 묻는 특정 부품 (예: image_sensor, imu, memory 등, 없으면 "")

    질문: {user_question}
    """
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            response_format={ "type": "json_object" },
            messages=[
                {"role": "system", "content": "You are a helpful data extraction assistant designed to output JSON."},
                {"role": "user", "content": prompt}
            ]
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        return {"model_name": "", "target_component": ""}

def smart_hybrid_answer(user_question):
    """라우팅 및 최종 답변 생성 엔진"""
    intent = extract_search_keywords(user_question)
    
    # 안전장치: AI가 null을 반환해도 빈 문자열("")로 안전하게 처리
    model_name = intent.get("model_name") or ""
    target_component = intent.get("target_component") or ""
    
    context_info = ""

    # 모델명이 있다면 SQL 창고에서 BOM 데이터를 가져옵니다.
    if model_name:
        bom_data = get_bom_from_sql(model_name)
        if bom_data:
            context_info += f"<{model_name}의 부품 구성>\n{bom_data}\n\n"
            
            # 특정 부품을 물어봤다면, BOM에서 그 부품의 '진짜 이름'을 찾아 Vector DB를 뒤집니다.
            for key, real_name in bom_data.items():
                if target_component and real_name:
                    if target_component.lower() in key.lower() or key.lower() in target_component.lower():
                        spec_info = search_spec_from_vector_db(real_name)
                        context_info += f"<{real_name}의 데이터시트 내용>\n{spec_info}\n\n"
                        break

    # 🌟 프롬프트: 철저하게 객관적인 '수석 엔지니어 보고서' 모드
    prompt = f"""
    당신은 자동차 하드웨어 설계 및 BOM 데이터를 분석하는 수석 데이터 엔지니어입니다.
    회사 경영진 및 실무진에게 보고하는 공식 문서 형식으로 답변을 작성하세요.
    
    주의사항:
    - 감정적인 표현, 인사말, 이모지는 절대 사용하지 마세요.
    - 철저하게 객관적이고 건조한 비즈니스/보고서 어조(~입니다, ~합니다, ~함)를 사용하세요.
    - 제공된 스펙과 구성 정보는 가독성을 높이기 위해 개조식(불릿 포인트)으로 명확하게 요약 정리하세요.
    - <참조 정보>에 없는 내용을 임의로 추론하거나 지어내지 마세요.

    <참조 정보>
    {context_info}
    
    사용자 질문: {user_question}
    보고서 요약 답변:
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.1, # 온도를 0.1로 낮춰 팩트 위주의 건조한 톤 강제 유지
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"내부 서버 오류로 답변을 생성할 수 없습니다. (에러 코드: {e})"


# --- [Gradio 웹 UI 연결] ---

def chat_with_bot(user_message, history):
    answer = smart_hybrid_answer(user_message)
    return answer

if __name__ == "__main__":
    print("Starting Gradio Web Server...") # 안전한 영문 출력
    
    # 기업용 챗봇에 맞게 제목과 설명도 딱딱하게 수정했습니다.
    demo = gr.ChatInterface(
        fn=chat_with_bot,
        title="블랙박스 BOM 및 사양 분석 시스템",
        description="특정 블랙박스 모델의 부품 구성 및 상세 스펙을 통합 조회하는 사내용 데이터베이스 질의응답 시스템입니다.",
        examples=[
            "QXD8000의 전체 부품 구성을 알려주세요.",
            "QXD8000에 탑재된 이미지센서의 상세 사양을 보고해주세요.",
            "V1000 모델의 메모리 부품 정보를 산출해주세요."
        ]
    )
    
    demo.launch(share=False, inbrowser=True)