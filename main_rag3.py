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

def get_full_bom_with_specs(model_name):
    """
    [보완] bom_table과 component_info를 결합하여 
    모델에 들어가는 모든 부품의 상세 정보(티어, 가격 등)를 한꺼번에 가져옵니다.
    """
    # 1. 먼저 해당 모델의 BOM(부품명들)을 가져옵니다.
    cursor.execute("SELECT * FROM bom_table WHERE model_name = ? COLLATE NOCASE", (model_name,))
    bom_row = cursor.fetchone()
    
    if not bom_row:
        return None

    # 컬럼명 리스트 (image_sensor, processor 등)
    col_names = [description[0] for description in cursor.description]
    bom_dict = dict(zip(col_names, bom_row))
    
    # 2. 각 부품명을 기반으로 component_info에서 상세 스펙을 Join하여 수집합니다.
    full_info = {}
    total_price = 0
    
    # 분석할 부품 컬럼들
    target_cols = ['image_sensor', 'processor', 'memory', 'imu', 'gps', 'wifi_module', 'power', 'rtc']
    
    for col in target_cols:
        comp_name = bom_dict.get(col)
        if comp_name:
            cursor.execute("""
                SELECT category, tier, estimated_price_usd 
                FROM component_info 
                WHERE component_name = ?
            """, (comp_name,))
            spec = cursor.fetchone()
            if spec:
                full_info[col] = {
                    "name": comp_name,
                    "category": spec[0],
                    "tier": spec[1],
                    "price": spec[2]
                }
                total_price += spec[2] if spec[2] else 0
            else:
                full_info[col] = {"name": comp_name, "note": "상세 스펙 없음"}

    return {"bom": full_info, "total_estimated_price": total_price}

def search_models_by_tier_or_brand(brand=None, tier=None, category=None):
    """
    [보완] 특정 티어의 부품을 사용하는 모델을 찾기 위해 테이블을 JOIN하여 검색합니다.
    """
    query = """
        SELECT b.brand, b.model_name, c.component_name, c.tier
        FROM bom_table b
        JOIN component_info c ON (
            b.image_sensor = c.component_name OR 
            b.processor = c.component_name OR 
            b.memory = c.component_name OR 
            b.gps = c.component_name
        )
        WHERE 1=1
    """
    params = []
    if brand:
        query += " AND b.brand LIKE ?"
        params.append(f"%{brand}%")
    if tier:
        query += " AND c.tier LIKE ?"
        params.append(f"%{tier}%")
    if category:
        query += " AND c.category LIKE ?"
        params.append(f"%{category}%")

    try:
        cursor.execute(query, params)
        return cursor.fetchall()
    except Exception as e:
        return f"Error: {e}"

# --- [수정된 답변 엔진] ---

def smart_hybrid_answer(user_question):
    intent = extract_advanced_keywords(user_question)
    model_name = intent.get("model_name") or ""
    brand = intent.get("brand") or ""
    tier = intent.get("tier") or ""
    target_comp = intent.get("target_component") or ""
    comp_keyword = intent.get("component_keyword") or ""
    
    context_info = ""

    # 1. 특정 모델의 모든 상세 정보 (가격 합계 포함) 조회
    if model_name:
        full_data = get_full_bom_with_specs(model_name)
        if full_data:
            context_info += f"### {model_name} 상세 분석 데이터 (BOM & Specs)\n"
            context_info += json.dumps(full_data, indent=2, ensure_ascii=False) + "\n\n"

    # 2. 티어 기반 또는 브랜드 기반 조건 검색 (JOIN 활용)
    if tier or brand:
        tier_results = search_models_by_tier_or_brand(brand=brand, tier=tier)
        if tier_results:
            context_info += f"### 조건 검색 결과 (티어/브랜드 기준)\n{tier_results}\n\n"

    # 3. Vector DB 검색 (기존 로직 유지)
    search_query = comp_keyword if comp_keyword else (model_name if model_name else user_question)
    vector_docs = search_spec_from_vector_db(search_query)
    context_info += f"### 기술 문서 참조\n{vector_docs}\n\n"

    # 4. 최종 답변 생성 (엔지니어 페르소나 강화)
    prompt = f"""
    당신은 자동차 하드웨어 및 BOM 비용 분석 전문가입니다. 
    제공된 <참조 정보>에는 모델의 부품 구성, 각 부품의 티어(Tier), 가격(USD) 정보가 포함되어 있습니다.
    
    질문에 답변할 때 다음 지침을 엄격히 준수하세요:
    1. 가격 관련 질문: 'price' 항목들을 합산하여 총액을 계산하거나 개별 가격을 명시하세요.
    2. 티어 관련 질문: 'tier' 항목(High, Mid, Low)을 확인하여 답변하세요.
    3. JOIN 분석: 어떤 부품이 특정 티어에 해당하는지 참조 정보에서 찾아 연결하세요.
    
    <참조 정보>
    {context_info}
    
    질문: {user_question}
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