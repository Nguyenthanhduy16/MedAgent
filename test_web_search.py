import logging
from query.medical_query_pipeline import MedicalQueryPipeline

# Tắt log rác, chỉ giữ lại log của hệ thống
logging.basicConfig(level=logging.INFO)

def test_web_fallback():
    pipeline = MedicalQueryPipeline(max_retries=1) # Giảm retry để test nhanh
    
    # Câu hỏi về một thứ rất mới hoặc không có trong database
    query = "Thông tin mới nhất về dịch bệnh Marburg tại Châu Phi tháng 4 năm 2024"
    
    print(f"\n đang xử lý câu hỏi: {query}\n")
    result = pipeline.process_query(query)
    
    print("\n--- KẾT QUẢ ---")
    print(f"Câu trả lời: {result.answer[:200]}...")
    print(f"Nguồn: {result.sources}")
    print("\n các bước đã thực hiện:")
    for step in result.steps:
        print(f"  {step}")

if __name__ == "__main__":
    test_web_fallback()
