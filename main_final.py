import sqlite3
import chromadb
import json
from langchain_huggingface import HuggingFaceEmbeddings
from openai import OpenAI

# 1. API 키 직접 입력 (테스트 환경용)
# 🚨 주의: 깃허브에 올리실 때는 이 부분을 반드시 지우거나 다시 .env로 변경하셔야 합니다!
client = OpenAI(api_key="")

# 2. 임베딩 모델 설정 (사용하신 Qwen 모델)
print("🔍 임베딩 모델을 준비합니다...")
embedding_model = HuggingFaceEmbeddings(
    model_name="Qwen/Qwen3-Embedding-0.6B",
    encode_kwargs={'normalize_embeddings': True}
)

# 3. Chroma DB 및 SQLite DB 연결
print("🔍 데이터베이스를 연결합니다...")
chroma_client = chromadb.PersistentClient(path="./chroma_db_qwen")

collections = chroma_client.list_collections()
if not collections:
    print("❌ 에러: 지정된 경로에 ChromaDB 컬렉션이 존재하지 않습니다.")
    exit()

collection_name = collections[0].name
collection = chroma_client.get_collection(name=collection_name)

sqlite_conn = sqlite3.connect('dashcam_rag.db')
cursor = sqlite_conn.cursor()


# --- [기능 함수 정의] ---

def get_bom_from_sql(model_name):
    """
    [STEP 1] SQL 창고에서 특정 블랙박스 모델의 전체 부품(BOM) 목록을 정확히 가져옵니다.
    """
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
    """
    [STEP 2] Vector DB 창고에서 '정확한 부품명'으로 스펙 문서를 검색합니다.
    """
    query_vector = embedding_model.embed_query(f"{component_name} specifications and features")
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=2 # 핵심 정보만 2개 정도 가져옵니다.
    )
    
    context = ""
    for content in results['documents'][0]:
        context += f"- {content}\n"
    return context

def extract_search_keywords(user_question):
    """
    [STEP 3] 질문을 분석해서 모델명과 궁금해하는 부품 종류를 스스로 뽑아냅니다.
    """
    prompt = f"""
    사용자의 질문에서 다음 두 가지 정보를 추출해 JSON 형식으로 반환해줘.
    1. model_name: 블랙박스 모델명 (예: QXD8000, 없으면 "")
    2. target_component: 스펙이나 정보를 묻는 특정 부품 (예: image_sensor, imu, memory 등, 없으면 "")

    질문: {user_question}
    """
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        response_format={ "type": "json_object" },
        messages=[
            {"role": "system", "content": "You are a helpful data extraction assistant designed to output JSON."},
            {"role": "user", "content": prompt}
        ]
    )
    return json.loads(response.choices[0].message.content)

def smart_hybrid_answer(user_question):
    """
    [최종] 라우팅 및 답변 생성 엔진
    """
    # 1. AI가 스스로 질문을 읽고 타겟 키워드를 알아냅니다.
    intent = extract_search_keywords(user_question)
    model_name = intent.get("model_name", "")
    target_component = intent.get("target_component", "")
    
    print(f"🕵️‍♂️ [AI 분석 결과] 찾을 모델: {model_name}, 타겟 부품: {target_component}")

    context_info = ""

    # 2. 모델명이 있다면 SQL 창고에서 BOM 데이터를 쓸어옵니다.
    if model_name:
        bom_data = get_bom_from_sql(model_name)
        if bom_data:
            context_info += f"<{model_name}의 부품 구성>\n{bom_data}\n\n"
            
            # 3. 특정 부품을 물어봤다면, BOM에서 그 부품의 '진짜 이름'을 찾아 Vector DB를 뒤집니다.
            for key, real_name in bom_data.items():
                if target_component and (target_component.lower() in key.lower() or key.lower() in target_component.lower()):
                    spec_info = search_spec_from_vector_db(real_name)
                    context_info += f"<{real_name}의 데이터시트 내용>\n{spec_info}\n\n"
                    break

    # 4. 회사 보고서용으로 변경된 프롬프트!
    prompt = f"""
    당신은 자동차 하드웨어 설계 및 BOM 데이터를 분석하는 수석 엔지니어입니다.
    사용자의 질문에 대해 아래 제공된 <참조 정보>를 바탕으로 전문적이고 격식 있는 비즈니스/보고서 형식으로 답변을 작성하세요.
    
    주의사항:
    - 감정적인 표현이나 불필요한 서술어는 배제하고, 객관적이고 명확한 어조(~입니다, ~합니다)를 사용하세요.
    - 부품 스펙이나 구성 정보는 가독성 높은 구조(개조식, 불릿 포인트 등)로 정리하여 보고서처럼 작성하세요.
    - 참조 정보에 없는 내용을 추론하거나 억지로 지어내지 마세요.

    <참조 정보>
    {context_info}
    
    사용자 질문: {user_question}
    답변:
    """

    print("👨‍🍳 GPT가 정보를 종합하여 답변을 생성 중입니다...\n")
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.1, # 온도를 대폭 낮춰서 건조하고 정확한 톤 유지
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    print("-" * 50)
    question = "QXD8000에 들어가는 부품들은 어떻게 구성되어 있어? 그리고 거기에 들어가는 이미지센서 스펙 좀 자세히 설명해줄래?"
    print(f"❓ 사용자 질문: {question}\n")
    
    answer = smart_hybrid_answer(question)
    
    print(f"🌟 [최종 AI 답변]\n{answer}")
    print("-" * 50)
    
    sqlite_conn.close()