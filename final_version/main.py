import json
from llm import extract_symptoms_from_input, get_user_friendly_advice, generate_fallback_response
from forward import forward_chaining_best_match
from symptom_filter import filter_valid_symptoms, validate_json_structure

if __name__ == '__main__':
    # kiểm tra và tải rules từ file JSON
    if not validate_json_structure("output.json"):
        print("File output.json không hợp lệ")
        exit(1)
    
    with open("output.json", "r", encoding="utf-8") as f:
        rules = json.load(f)
    
    # nhập và xử lý triệu chứng
    user_input = input("Nhập triệu chứng mà bạn đang gặp phải:\n> ")
    symptoms = extract_symptoms_from_input(user_input)
    filtered_symptoms = filter_valid_symptoms(symptoms, json_path="output.json")
    
    print(f"\nTriệu chứng đã xác định: {', '.join(filtered_symptoms)}")
    
    # suy diễn tiến để tìm tình trạng phù hợp
    conclusions, top_match = forward_chaining_best_match(rules, filtered_symptoms)
    
    # hiển thị kết quả
    if conclusions and top_match:
        print(f"\nTìm thấy {len(conclusions)} tình trạng phù hợp:")
        print(f"\n--- Kết quả 1 ---")
        print(f"Tình trạng: {top_match['conclusion']}")
        print(f"Lời khuyên: {top_match['advice']}")

        # đảm bảo advice không rỗng
        advice = top_match.get('advice', '').strip()
        conclusion = top_match.get('conclusion', '').strip()
        
        if advice:
            response = get_user_friendly_advice(
                filtered_symptoms, 
                conclusion, 
                advice
            )
            print(f"Tư vấn: {response}")
        else:
            print("Không có lời khuyên cụ thể từ hệ thống → Sử dụng AI tổng quát:")
            fallback_response = generate_fallback_response(filtered_symptoms)
            print(f"Tư vấn: {fallback_response}")
    else:
        print("\nKhông tìm thấy tình trạng phù hợp → Sử dụng AI tổng quát:")
        fallback_response = generate_fallback_response(filtered_symptoms)
        print(f"Tư vấn: {fallback_response}")
    
    # debug info (có thể bỏ comment để kiểm tra)
    # print(f"\nDebug - Số symptoms gốc: {len(symptoms)}")
    # print(f"Debug - Số symptoms sau filter: {len(filtered_symptoms)}")
    # print(f"Debug - Top match: {top_match}")