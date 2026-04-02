import sqlite3
import chromadb
from langchain_huggingface import HuggingFaceEmbeddings
from openai import OpenAI

# 1. 임베딩 모델 설정 (사용하신 Qwen 모델)
embedding_model = HuggingFaceEmbeddings(
    model_name="Qwen/Qwen3-Embedding-0.6B",
    encode_kwargs={'normalize_embeddings': True}
)

# 2. 클라이언트 및 DB 설정
client = OpenAI(api_key="")
chroma_client = chromadb.PersistentClient(path="./chroma_db_qwen")

# [핵심] 현재 DB에 있는 컬렉션 목록을 가져와서 첫 번째 것을 자동으로 선택합니다.
collections = chroma_client.list_collections()
if not collections:
    print("❌ 에러: 지정된 경로에 ChromaDB 컬렉션이 존재하지 않습니다.")
    exit()

# 첫 번째 컬렉션 이름을 가져옵니다.
collection_name = collections[0].name
print(f"✅ '{collection_name}' 컬렉션을 성공적으로 로드했습니다.")
collection = chroma_client.get_collection(name=collection_name)

# SQLite 연결
sqlite_conn = sqlite3.connect('dashcam_rag.db')
cursor = sqlite_conn.cursor()

def get_detailed_info(comp_name):
    """
    부품명을 기반으로 component_info와 bom_table에서 정보를 가져옵니다.
    """
    # 1. component_info 테이블에서 사양 조회
    cursor.execute("""
        SELECT category, tier, estimated_price_usd 
        FROM component_info 
        WHERE component_name = ?
    """, (comp_name,))
    comp_res = cursor.fetchone()
    
    # 2. bom_table에서 해당 부품이 들어간 모델들 조회
    # 각 부품 컬럼들을 모두 검사합니다.
    cursor.execute("""
        SELECT brand, model_name 
        FROM bom_table 
        WHERE image_sensor=? OR processor=? OR memory=? OR imu=? OR gps=? OR wifi_module=? OR power=? OR rtc=?
    """, [comp_name]*8)
    bom_res = cursor.fetchall()
    
    info_text = f"\n[DB 검색 결과: {comp_name}]\n"
    if comp_res:
        info_text += f"- 분류: {comp_res[0]}, 등급: {comp_res[1]}, 가격: ${comp_res[2]}\n"
    if bom_res:
        models = ", ".join([f"{r[0]} {r[1]}" for r in bom_res])
        info_text += f"- 사용 모델: {models}\n"
    
    return info_text

def search_and_answer(user_question):
    # 단계 1: 질문 임베딩 및 벡터 검색
    query_vector = embedding_model.embed_query(user_question)
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=3
    )

    combined_context = ""
    for i in range(len(results['documents'][0])):
        content = results['documents'][0][i]
        
        # --- [안전한 데이터 추출 로직] ---
        metadata = results['metadatas'][0][i]
        doc_id = results['ids'][0][i]
        
        comp_name = ""
        # 1. 메타데이터가 존재할 때만 get 호출
        if metadata is not None:
            comp_name = metadata.get('component_name', '')
            
        # 2. 메타데이터에 이름이 없거나 None이면 doc_id를 부품명으로 시도
        if not comp_name:
            comp_name = doc_id 
        # -------------------------------

        # SQLite에서 추가 정보 조회 (부품 정보 + BOM 탑재 모델)
        sql_info = get_detailed_info(comp_name)
        
        combined_context += f"\n--- 참조 정보 {i+1} ---\n[문서 본문]: {content}\n[DB 상세 사양]: {sql_info}\n"

    # 단계 2: GPT-4o-mini 답변 생성
    prompt = f"""
    당신은 자동차 블랙박스 부품 전문가입니다. 아래 제공된 [참조 정보]를 활용하여 질문에 답하세요.
    사용자가 질문한 부품의 사양과 해당 부품이 어떤 블랙박스 모델에 들어가는지(BOM 정보)를 상세히 설명해야 합니다.

    [참조 정보]
    {combined_context}
    
    질문: {user_question}
    답변:
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    question = "H5TQ2G83DFR 부품의 정보와 어떤 모델에 쓰이는지 알려줘"
    print(f"🔍 질문 처리 중: {question}")
    answer = search_and_answer(question)
    print(f"\n🌟 최종 답변:\n{answer}")

sqlite_conn.close()