import sys
import os
import sqlite3
import chromadb
import json
import gradio as gr
from langchain_huggingface import HuggingFaceEmbeddings
from openai import OpenAI

# 🚨 인코딩 에러 방지
os.environ["PYTHONUTF8"] = "1"
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

# 1. API 키 설정 (환경변수 연동)
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# 2. 임베딩 모델 준비
print("Searching for Vector DB and Models...")
embedding_model = HuggingFaceEmbeddings(
    model_name="Qwen/Qwen3-Embedding-0.6B",
    encode_kwargs={'normalize_embeddings': True}
)

# 3. 데이터베이스 연결
chroma_client = chromadb.PersistentClient(path="./chroma_db_qwen")
collection = chroma_client.get_collection(name=chroma_client.list_collections()[0].name)
sqlite_conn = sqlite3.connect('dashcam_rag.db', check_same_thread=False)
cursor = sqlite_conn.cursor()

# --- [기능 함수 정의] ---

def search_models_by_condition(brand=None, tier=None, component_keyword=None):
    """에러가 발생하던 SQL 쿼리를 DB 구조에 맞게 수정합니다."""
    # 1. 'tier' 매핑 (사용자가 '저가형'이라 하면 'Low'로 검색)
    tier_map = {"저가형": "Low", "중가형": "Mid", "고가형": "High", "Entry": "Low", "Flagship": "High"}
    db_tier = tier_map.get(tier, tier)

    # 2. 쿼리 시작 (bom_table 기준으로 작성)
    query = "SELECT brand, model_name FROM bom_table WHERE 1=1"
    params = []
    
    if brand:
        query += " AND brand LIKE ?"
        params.append(f"%{brand}%")
        
    # 🚨 수정 포인트: 만약 bom_table에 tier 컬럼이 없다면, 
    # 이 조건은 주석 처리하거나 실제 등급 정보가 있는 테이블과 JOIN해야 합니다.
    # 일단 에러 방지를 위해 tier 조건은 제거하거나 정확한 컬럼명으로 교체하세요.
    # 만약 tier 정보를 꼭 검색하고 싶다면 아래와 같이 작성합니다 (단, 컬럼이 있을 때만!)
    """
    if db_tier:
        query += " AND tier LIKE ?"  # <-- DB에 tier 컬럼이 실제로 있을 때만 사용!
        params.append(f"%{db_tier}%")
    """

    if component_keyword:
        # 모든 부품 컬럼을 뒤져서 키워드가 포함된 모델을 찾습니다.
        query += """ AND (image_sensor LIKE ? OR processor LIKE ? OR memory LIKE ? 
                    OR imu LIKE ? OR gps LIKE ? OR wifi_module LIKE ?)"""
        params.extend([f"%{component_keyword}%"] * 6)
        
    try:
        cursor.execute(query, params)
        return cursor.fetchall()
    except sqlite3.OperationalError as e:
        print(f"SQL 실행 오류: {e}")
        return []

def get_bom_from_sql(model_name):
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

def search_spec_from_vector_db(keyword):
    """Vector DB에서 키워드와 관련된 기술 문서를 검색합니다."""
    query_vector = embedding_model.embed_query(f"{keyword} specifications and technical details")
    results = collection.query(query_embeddings=[query_vector], n_results=3)
    return "\n".join([f"- {doc}" for doc in results['documents'][0]])

def extract_advanced_keywords(user_question):
    prompt = f"""
    사용자 질문에서 검색 매개변수를 추출하여 JSON으로 반환하세요.
    1. model_name: 모델명
    2. brand: 브랜드(아이나비, 파인뷰 등)
    3. tier: 등급(저가형, 고가형 등)
    4. target_component: 궁금해하는 부품 종류(image_sensor 등)
    5. component_keyword: 부품 브랜드나 특징(Sony, 32GB 등)

    질문: {user_question}
    """
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            response_format={ "type": "json_object" },
            messages=[{"role": "system", "content": "You are a hardware analyst."},
                      {"role": "user", "content": prompt}]
        )
        return json.loads(response.choices[0].message.content)
    except:
        return {}

def smart_hybrid_answer(user_question):
    intent = extract_advanced_keywords(user_question)
    model_name = intent.get("model_name") or ""
    brand = intent.get("brand") or ""
    tier = intent.get("tier") or ""
    component_keyword = intent.get("component_keyword") or ""
    
    context_info = ""

    # [STEP 1] SQL 검색 시도
    # 특정 모델 정보
    if model_name:
        bom_data = get_bom_from_sql(model_name)
        if bom_data:
            context_info += f"### {model_name} BOM 구성 정보\n{bom_data}\n\n"
    
    # 조건 검색 (브랜드, 등급, 부품 키워드)
    related_models = search_models_by_condition(brand=brand, tier=tier, component_keyword=component_keyword)
    if related_models:
        model_list = ", ".join([f"{m[0]} {m[1]}" for m in related_models])
        context_info += f"### 조건 부합 모델 목록\n{model_list}\n\n"

    # [STEP 2] Vector DB 검색 (보완의 핵심)
    # SQL 결과가 만족스럽지 않거나, 구체적인 부품 기술 정보가 필요할 때 실행
    search_query = component_keyword if component_keyword else (model_name if model_name else user_question)
    vector_docs = search_spec_from_vector_db(search_query)
    if vector_docs:
        context_info += f"### 관련 기술 데이터시트 요약\n{vector_docs}\n\n"

    # [STEP 3] 최종 보고서 생성
    prompt = f"""
    당신은 수석 데이터 엔지니어입니다. 아래 <참조 정보>를 바탕으로 사용자 질문에 답하세요.
    
    지침:
    1. <참조 정보>에 있는 내용을 기반으로 추론하여 답변하세요. 
       (예: 리스트에 Sony 센서 모델명이 있고, 데이터시트에 그 모델 사양이 있다면 연결해서 설명)
    2. 데이터가 부족하다면 아는 범위 내에서 기술적 답변을 하되, DB에 없음을 명시하세요.
    3. 보고서 형식으로 작성하며 이모지는 생략하세요.

    <참조 정보>
    {context_info if context_info.strip() else "해당 조건에 대한 직접적인 SQL 결과가 없습니다."}
    
    사용자 질문: {user_question}
    최종 보고서:
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0, # 정확도 극대화
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"분석 중 오류가 발생했습니다: {e}"

# --- [Gradio 인터페이스] ---

if __name__ == "__main__":
    demo = gr.ChatInterface(
        fn=lambda msg, hist: smart_hybrid_answer(msg),
        title="블랙박스 BOM 하이브리드 분석 시스템 (V2)",
        description="SQL 데이터베이스와 기술 문서(Vector DB)를 통합하여 부품 구성을 분석합니다.",
        examples=[
            "Sony 이미지 센서를 사용하는 모델 목록과 그 특징을 알려주세요.",
            "저가형(Low) 등급에 해당하는 모델은 어떤 것들이 있습니까?",
            "32GB 메모리를 탑재한 모델들을 보고서 형식으로 정리해 주세요.",
            "QXD8000의 이미지 센서 상세 사양을 분석해 주세요."
        ]
    )
    demo.launch(share=False)