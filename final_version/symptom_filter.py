import json
import re
from rapidfuzz import fuzz

def filter_valid_symptoms(symptoms, json_path="output.json"):
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        if not data:
            print("File JSON trống")
            return symptoms

        # lấy tất cả conditions từ rules
        all_conditions = [c["condition"].lower() for c in data if "condition" in c]
        
        # tạo tập hợp tất cả triệu chứng từ các condition
        all_symptoms = set()
        for cond in all_conditions:
            # tách triệu chứng bằng "and" hoặc "or"
            for s in re.split(r"\s+and\s+|\s+or\s+", cond):
                cleaned_symptom = s.strip()
                if cleaned_symptom:
                    all_symptoms.add(cleaned_symptom)

        # lọc triệu chứng
        filtered = []
        for sym in symptoms:
            if not sym:
                continue
                
            sym = sym.strip().lower()
            
            # ưu tiên khớp chính xác
            if sym in all_symptoms:
                filtered.append(sym)
                continue

            # nếu không khớp chính xác, dùng fuzzy matching
            best_match = None
            best_score = 0
            
            for known_sym in all_symptoms:
                # sử dụng nhiều loại score để tăng độ chính xác
                token_score = fuzz.token_set_ratio(sym, known_sym)
                partial_score = fuzz.partial_ratio(sym, known_sym)
                ratio_score = fuzz.ratio(sym, known_sym)
                
                # kết hợp các score với trọng số
                combined_score = (token_score * 0.5 + partial_score * 0.3 + ratio_score * 0.2)
                
                if combined_score > best_score and combined_score >= 70:  # ngưỡng 80%
                    best_score = combined_score
                    best_match = known_sym

            if best_match:
                filtered.append(best_match)

        # loại bỏ trùng lặp nhưng giữ thứ tự
        result = list(dict.fromkeys(filtered))
        
        if not result:
            print("Không tìm thấy triệu chứng phù hợp trong database")
            # trả về một vài triệu chứng từ input gốc nếu không tìm thấy gì
            return symptoms[:2] if len(symptoms) >= 2 else symptoms
        
        return result
    
    except json.JSONDecodeError as e:
        print(f"Lỗi định dạng JSON: {e}")
        return symptoms
    except Exception as e:
        print(f"Lỗi khi lọc triệu chứng: {e}")
        return symptoms

def get_all_symptoms_from_json(json_path="output.json"):
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        all_symptoms = set()
        for rule in data:
            if "condition" in rule:
                condition = rule["condition"].lower()
                for s in re.split(r"\s+and\s+|\s+or\s+", condition):
                    cleaned_symptom = s.strip()
                    if cleaned_symptom:
                        all_symptoms.add(cleaned_symptom)
        
        return all_symptoms
    
    except Exception as e:
        print(f"Lỗi khi lấy triệu chứng từ JSON: {e}")
        return set()

def validate_json_structure(json_path="output.json"):
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            print("JSON phải là một mảng")
            return False
        
        required_fields = ["condition", "conclusion"]
        for i, rule in enumerate(data):
            if not isinstance(rule, dict):
                print(f"Rule {i} phải là một object")
                return False
            
            for field in required_fields:
                if field not in rule:
                    print(f"Rule {i} thiếu trường '{field}'")
                    return False
        
        print(f"File JSON hợp lệ với {len(data)} rules")
        return True
    
    except json.JSONDecodeError as e:
        print(f"Lỗi định dạng JSON: {e}")
        return False
    except Exception as e:
        print(f"Lỗi khi kiểm tra JSON: {e}")
        return False