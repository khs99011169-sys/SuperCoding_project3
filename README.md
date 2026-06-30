# 전자부품 데이터시트 RAG Q&A 시스템

전자부품 **데이터시트(PDF)** 를 업로드하면, 자연어로 질문하고 **문서 근거에 기반한 답변**을 받을 수 있는 RAG(검색 증강 생성) 파이프라인입니다. 수백 페이지의 사양서를 일일이 찾아보지 않고, "이 부품의 동작 전압 범위는?" 처럼 물으면 관련 문단을 검색해 GPT가 한국어로 답합니다.

## 🔧 무엇을 풀었나
엔지니어가 부품 데이터시트에서 원하는 사양을 찾는 데 드는 시간을 줄이기 위해, PDF를 검색 가능한 지식베이스로 만들고 LLM이 근거 기반으로 답하도록 설계했습니다. (환각 방지를 위해 검색된 문서 조각 안에서만 답하도록 프롬프트를 제약)

## 🧱 아키텍처
```
PDF 데이터시트 → 파싱 → 텍스트 청킹 → 임베딩 → 벡터DB 저장
                                              ↓
            사용자 질문 → 유사 문단 검색(Retrieval) → LLM 답변 생성(Generation)
```

## 🛠 기술 스택
- **언어/프레임워크**: Python, LangChain
- **임베딩**: HuggingFace `Qwen/Qwen3-Embedding-0.6B`
- **벡터DB**: ChromaDB
- **LLM**: OpenAI GPT-4o-mini
- **API**: `api/main_ragfinal.py`

## 📁 폴더 구조
```
src/    pdf_parser.py · make_chunks.py · build_vectordb.py · rag_pipeline.py
api/    main_ragfinal.py   (RAG 응답 API)
data/   parsed_texts · chunked_texts · datasheet · sql
notebooks/  실험·검증 노트북 + 테스트(test_chunk/test_query/test_vectordb)
```

## ▶️ 실행
```bash
pip install -r requirements.txt
# OpenAI API 키는 .env 또는 환경변수로 설정 (코드에 직접 입력 금지)
export OPENAI_API_KEY=YOUR_KEY
python src/build_vectordb.py     # 1) 데이터시트 → 벡터DB 구축
python src/rag_pipeline.py       # 2) 질의응답 실행
```

## 💡 배운 점
- 임베딩 모델·청킹 단위·프롬프트 제약에 따라 검색 정확도와 답변 품질이 크게 달라진다는 것을 실험으로 확인했습니다.
- "데이터를 잘 검색해 근거로 답한다"는 RAG의 핵심을, 실제 도메인 문서(데이터시트)에 적용해 end-to-end로 구현했습니다.

---
*LG전자 DX School / 슈퍼코딩 학습 과정에서 진행한 개인 프로젝트입니다.*
