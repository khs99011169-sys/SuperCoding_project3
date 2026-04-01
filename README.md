1.사전준비:datasheet, bom_data.csv, component_info.csv 다운 후 build_db.py로 bom_data와 component_info 테이블 sql화:dashcam_rag.db 생성
2.텍스트 추출,파서: pdf_parser.py코드 실행->parsed_texts, extracted_images 생성
3.텍스트 청킹: make_chunk.py실행-> chunked_texts 폴더생성
4.텍스트 임베딩,vector db에 연동: build_vectordb.py실행 -> chroma_db_qwen 폴더생성
5.텍스트 임베딩이 vectordb에 잘 연동되었는지 test: test_search.py
6.잘 연동되었으면 RAG를 적용한 코드: rag_final.py

테스트코드: txt_chunk.py(파싱된 텍스트의 chunk_size,overlap을 테스트해서make_chunk.py에 들어가는 파라미터값 채택)
            test_query.py(sql화한 bom_table,component_info_table이 sql연산에서 잘 작동하는지 테스트하는 코드)
