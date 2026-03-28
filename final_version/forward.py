from rapidfuzz import fuzz
import re

# suy diễn tiến để tìm rule phù hợp nhất
def forward_chaining_best_match(rules, initial_facts):
    if not rules or not initial_facts:
        return [], {}
    
    best_matches = []  # danh sách lưu các kết quả khớp
    facts = [f.lower().strip() for f in initial_facts if f.strip()]
    
    if not facts:
        return [], {}

    # duyệt qua các rules
    for rule in rules:
        if "condition" not in rule or "conclusion" not in rule:
            continue
            
        condition_str = rule["condition"].lower().strip()
        conclusion = rule["conclusion"]
        advice = rule.get("advice", "Hãy tìm kiếm sự hỗ trợ từ chuyên gia")

        # phân tích điều kiện: là "and", "or", hay một điều kiện duy nhất
        if " and " in condition_str:
            conditions = re.split(r"\s+and\s+", condition_str)
            logic = "and"
        elif " or " in condition_str:
            conditions = re.split(r"\s+or\s+", condition_str)
            logic = "or"
        else:
            conditions = [condition_str]
            logic = "and"
            
        # làm sạch các điều kiện
        conditions = [c.strip() for c in conditions if c.strip()]
        
        if not conditions:
            continue
        
        # tính điểm khớp cho từng điều kiện
        match_scores = []
        for condition in conditions:
            best_score = 0
            best_fact = None
            
            for fact in facts:
                # tính các loại điểm tưởng đồng
                partial_score = fuzz.partial_ratio(condition, fact)
                token_score = fuzz.token_set_ratio(condition, fact)
                ratio_score = fuzz.ratio(condition, fact)
                
                # tổng hợp điểm có trọng số
                combined_score = (partial_score * 0.4 + token_score * 0.4 + ratio_score * 0.2)
                
                if combined_score > best_score:
                    best_score = combined_score
                    best_fact = fact
            
            match_scores.append({
                'score': best_score,
                'condition': condition,
                'matched_fact': best_fact
            })

        # áp dụng logic AND hoặc OR để đánh giá rule
        if logic == "and":
            # với AND: tất cả điều kiện phải đạt ngưỡng tối thiểu
            valid_scores = [m['score'] for m in match_scores if m['score'] >= 25]
            if len(valid_scores) == len(match_scores):
                avg_score = sum(valid_scores) / len(valid_scores)
            else:
                avg_score = 0  # không đủ điều kiện
        else:  # logic == "or"
            # với OR: chỉ cần 1 điều kiện đạt ngưỡng
            valid_scores = [m['score'] for m in match_scores if m['score'] >= 25]
            if valid_scores:
                avg_score = max(valid_scores)
            else:
                avg_score = 0
        
        # lưu vào danh sách tất cả rule đã tính điểm    
        best_matches.append({
            'score': avg_score,
            'conclusion': conclusion,
            'advice': advice,
            'logic': logic,
            'conditions': conditions,
            'match_details': match_scores
        })
    
    # sắp xếp kết quả theo điểm giảm dần
    best_matches.sort(key=lambda x: x['score'], reverse=True)
    # Trả về rule có điểm cao nhất nếu đạt ngưỡng
    if best_matches and best_matches[0]['score'] >= 25:
        top_match = best_matches[0]
        return [top_match['conclusion']], top_match
    else:
        return [], {}