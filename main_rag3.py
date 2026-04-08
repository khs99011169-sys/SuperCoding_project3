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
print("🔍 임베딩 모델을 로드 중입니다...")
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

def get_full_bom_with_specs(model_name):
    """모델의 모든 부품 스펙과 가격 합계를 JOIN하여 가져옵니다."""
    cursor.execute("SELECT * FROM bom_table WHERE model_name = ? COLLATE NOCASE", (model_name,))
    bom_row = cursor.fetchone()
    if not bom_row: return None

    col_names = [description[0] for description in cursor.description]
    bom_dict = dict(zip(col_names, bom_row))
    
    full_info = {}
    total_price = 0
    target_cols = ['image_sensor', 'processor', 'memory', 'imu', 'gps', 'wifi_module', 'power', 'rtc']
    
    for col in target_cols:
        comp_name = bom_dict.get(col)
        if comp_name:
            cursor.execute("SELECT category, tier, estimated_price_usd FROM component_info WHERE component_name = ?", (comp_name,))
            spec = cursor.fetchone()
            if spec:
                full_info[col] = {"name": comp_name, "category": spec[0], "tier": spec[1], "price": spec[2]}
                total_price += spec[2] if spec[2] else 0
            else:
                full_info[col] = {"name": comp_name, "note": "상세 스펙 없음"}
    return {"bom_details": full_info, "total_estimated_price_usd": total_price}

def search_models_by_join_condition(brand=None, tier=None, category=None):
    """[핵심] JOIN을 사용하여 특정 티어나 브랜드 조건에 맞는 모델을 검색합니다."""
    query = """
        SELECT DISTINCT b.brand, b.model_name, c.component_name, c.category, c.tier
        FROM bom_table b
        JOIN component_info c ON (
            b.image_sensor = c.component_name OR b.processor = c.component_name OR 
            b.memory = c.component_name OR b.imu = c.component_name OR
            b.gps = c.component_name OR b.wifi_module = c.component_name
        )
        WHERE 1=1
    """
    params = []
    if brand:
        query += " AND b.brand LIKE ? COLLATE NOCASE"
        params.append(f"%{brand}%")
    if tier:
        # '고가형' 등 한국어 대응을 위해 mapping 혹은 직접 매칭
        query += " AND c.tier LIKE ? COLLATE NOCASE"
        params.append(f"%{tier}%")
    if category:
        query += " AND c.category LIKE ? COLLATE NOCASE"
        params.append(f"%{category}%")

    try:
        cursor.execute(query, params)
        return cursor.fetchall()
    except Exception as e:
        print(f"SQL Error: {e}")
        return []

def search_spec_from_vector_db(keyword):
    """Vector DB 기술 문서 검색"""
    query_vector = embedding_model.embed_query(f"{keyword} specifications and technical details")
    results = collection.query(query_embeddings=[query_vector], n_results=3)
    return "\n".join([f"- {doc}" for doc in results['documents'][0]])

def extract_advanced_keywords(user_question):
    """[핵심] 질문에서 상세 검색 파라미터를 추출합니다."""
    prompt = f"""
    사용자 질문에서 검색 매개변수를 추출하여 JSON으로 반환하세요.
    1. model_name: 모델명 (예: QXD8000)
    2. brand: 브랜드 (예: Inavi, FineVu)
    3. tier: 티어 (High, Mid, Low)
    4. target_component: 부품 종류 (gps, image_sensor, processor 등)
    5. component_keyword: 부품 모델명이나 특징

    질문: {user_question}
    """
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            response_format={ "type": "json_object" },
            messages=[{"role": "system", "content": "You are a hardware data extractor."},
                      {"role": "user", "content": prompt}]
        )
        return json.loads(response.choices[0].message.content)
    except:
        return {}

def smart_hybrid_answer(user_question):
    """최종 하이브리드 답변 생성 엔진"""
    intent = extract_advanced_keywords(user_question)
    model_name = intent.get("model_name") or ""
    brand = intent.get("brand") or ""
    tier = intent.get("tier") or ""
    target_comp = intent.get("target_component") or ""
    comp_keyword = intent.get("component_keyword") or ""
    
    context_info = ""

    # 1. 특정 모델 상세 조회 (가격 포함)
    if model_name:
        full_data = get_full_bom_with_specs(model_name)
        if full_data:
            context_info += f"### {model_name} 분석 데이터\n{json.dumps(full_data, ensure_ascii=False)}\n\n"

    # 2. JOIN 조건 검색 (티어, 브랜드, 부품 카테고리)
    if tier or brand or target_comp:
        join_results = search_models_by_join_condition(brand=brand, tier=tier, category=target_comp)
        if join_results:
            context_info += f"### 검색 결과 (조건 부합 모델 리스트)\n{join_results}\n\n"

    # 3. Vector DB 기술 정보 검색
    v_query = comp_keyword if comp_keyword else (model_name if model_name else user_question)
    vector_docs = search_spec_from_vector_db(v_query)
    context_info += f"### 기술 문서 참조\n{vector_docs}\n\n"

    # 4. GPT 보고서 생성
    prompt = f"""
    당신은 자동차 하드웨어 수석 엔지니어입니다. 제공된 <참조 정보>를 바탕으로 보고서를 작성하세요.
    - 가격 질문: 'total_estimated_price_usd' 또는 개별 'price'를 참조해 합산하여 답변하세요.
    - 티어 질문: 검색 결과 리스트에 있는 모델들을 나열하고 각각의 티어 정보를 설명하세요.
    - 참조 정보에 없는 내용은 절대 지어내지 마세요.

    <참조 정보>
    {context_info if context_info.strip() else "검색된 직접적인 데이터가 없습니다."}

    질문: {user_question}
    최종 보고서:
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"분석 오류 발생: {e}"

# --- [Gradio UI] ---

demo = gr.ChatInterface(
    fn=lambda msg, hist: smart_hybrid_answer(msg),
    title="블랙박스 하이브리드 분석 시스템 V2.5",
    description="SQL JOIN과 Vector DB를 통합하여 모델별 티어, 가격, 상세 스펙을 분석합니다.",
    examples=[
        "Inavi 모델 중 High 티어 GPS를 사용하는 모델을 알려줘",
        "FineVu LXQ3000 부품들의 가격 총합은 얼마야?",
        "IMX678 센서를 쓰는 모델들은 어떤 티어의 프로세서를 주로 써?"
    ]
)

if __name__ == "__main__":
    demo.launch(share=False)
