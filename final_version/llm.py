import re
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os
from dotenv import load_dotenv
from symptom_filter import get_all_symptoms_from_json
import random

load_dotenv()

# Load model và tokenizer
try:
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2b", token=os.environ["HF_TOKEN"])
    model = AutoModelForCausalLM.from_pretrained("google/gemma-2b", token=os.environ["HF_TOKEN"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
except Exception as e:
    print(f"Lỗi tải model: {e}")
    tokenizer = model = None

def fallback_symptoms_from_json(json_path="output.json"):
    """Lấy symptoms từ file JSON làm fallback"""
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            rules = json.load(f)
        if rules:
            condition = rules[0]["condition"]
            symptoms = [s.strip() for s in re.split(r"and|or", condition.lower()) if s.strip()]
            return symptoms if symptoms else ["triệu chứng không xác định"]
    except:
        pass
    return ["triệu chứng không xác định"]

def extract_symptoms_from_input(user_input):
    """Trích xuất symptoms từ input của user"""
    # Thử tìm trong danh sách có sẵn trước
    known_symptoms = get_all_symptoms_from_json()
    matched_symptoms = [s for s in known_symptoms if s in user_input.lower()]
    
    if matched_symptoms:
        return list(dict.fromkeys(matched_symptoms))
    
    # Nếu không tìm thấy, dùng AI để trích xuất
    return extract_symptoms_llm(user_input)

def extract_symptoms_llm(user_input):
    """Dùng LLM để trích xuất symptoms"""
    if not tokenizer or not model:
        return fallback_symptoms_from_json()
    
    prompt = f'''Trích xuất triệu chứng từ: "{user_input}"
Chỉ liệt kê triệu chứng tâm lý, mỗi cái 1-3 từ, phân cách bằng dấu phẩy:
Triệu chứng:'''
    
    try:
        inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=60, temperature=0.3, 
                top_k=30, top_p=0.8, do_sample=True,
                pad_token_id=tokenizer.pad_token_id, repetition_penalty=1.1
            )
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        if "Triệu chứng:" in result:
            result = result.split("Triệu chứng:", 1)[-1]
        
        symptoms = [re.sub(r'^[0-9\.\-\s]+', '', s).strip().lower() 
                   for s in result.split(",") if s.strip()]
        return list(dict.fromkeys(symptoms)) or fallback_symptoms_from_json()
    except:
        return fallback_symptoms_from_json()

def clean_response(response):
    """Làm sạch response"""
    if not response:
        return ""
    
    # Loại bỏ prompt leaks và các ký tự không mong muốn
    prompt_leaks = ['TƯ VẤN:', 'LỜI TƯ VẤN:', 'Triệu chứng:', 'Tình trạng:', 'Viết lời', 'Hãy viết']
    for leak in prompt_leaks:
        if leak in response:
            response = response.split(leak)[-1]
    
    # Loại bỏ formatting thừa
    response = re.sub(r'<[^>]+>', '', response)  # HTML tags
    response = re.sub(r'^\s*[\+\-\*\d\.]\s*', '', response, flags=re.MULTILINE)  # List markers
    response = re.sub(r'[\.]{3,}', '...', response)  # Multiple dots
    response = re.sub(r'\?\s*\?', '?', response)  # Multiple question marks
    response = re.sub(r'\.+\s*[A-Z]', '. ', response)  # Fix sentence spacing
    response = re.sub(r'\n\s*\n\s*\n', '\n\n', response)  # Multiple newlines
    
    # Loại bỏ các câu hỏi không liên quan (thường xuất hiện do hallucination)
    lines = response.split('\n')
    filtered_lines = []
    for line in lines:
        line = line.strip()
        if line and not (line.startswith('.') and '?' in line):
            # Loại bỏ các câu hỏi ngẫu nhiên
            if not re.match(r'^[\.]*\s*[A-Z][^.]*\?', line):
                filtered_lines.append(line)
    
    # Ghép thành 1 đoạn
    result = ' '.join(filtered_lines).strip()
    
    # Loại bỏ phần đầu nếu bắt đầu bằng dấu chấm
    result = re.sub(r'^\.*\s*', '', result)
    
    return result

def rewrite_advice(symptoms, conclusion, advice, for_user=True):
    """Viết lại advice thành dạng thân thiện với user"""
    if not advice.strip():
        return generate_fallback_response(symptoms)
    
    # Giữ nguyên advice khẩn cấp
    emergency_keywords = ["khẩn cấp", "ngay lập tức", "liên hệ ngay", "gọi đến", "1900", "hotline"]
    if any(keyword in advice.lower() for keyword in emergency_keywords):
        starter = "Tôi hiểu bạn đang gặp khó khăn nghiêm trọng. " if for_user else ""
        return starter + advice
    
    if not for_user:
        return advice
    
    # Ưu tiên sử dụng AI để tạo sinh tự nhiên
    creative_advice = generate_creative_advice(symptoms, conclusion, advice)
    if creative_advice:
        return creative_advice
    
    # Fallback cuối cùng với template đơn giản
    return generate_simple_template(symptoms, conclusion, advice)

def generate_template_advice(symptoms, conclusion, advice):
    """Tạo advice bằng template thông minh"""
    symptoms_text = ', '.join(symptoms) if isinstance(symptoms, list) else str(symptoms)
    
    # Template dựa trên từ khóa trong advice
    if "yoga" in advice.lower() or "thiền" in advice.lower():
        templates = [
            f"Tôi hiểu {symptoms_text} đang làm bạn khó chịu. Để giải quyết {conclusion.lower()}, tôi khuyên bạn thử {advice.lower()}. Những hoạt động này sẽ giúp bạn thư giãn và tìm lại sự cân bằng.",
            f"Với tình trạng {conclusion.lower()}, việc {advice.lower()} có thể rất hiệu quả. Hãy bắt đầu từ từ, mỗi ngày 10-15 phút để cảm nhận sự thay đổi tích cực."
        ]
        return random.choice(templates)
    
    elif "nghỉ ngơi" in advice.lower() or "ngủ" in advice.lower():
        templates = [
            f"Tôi nhận thấy bạn đang trải qua {symptoms_text}. Đây có thể là dấu hiệu của {conclusion.lower()}. Hãy {advice.lower()} - cơ thể và tâm trí bạn cần thời gian để phục hồi.",
            f"Với {conclusion.lower()}, {advice.lower()} là điều quan trọng nhất. Hãy tạo môi trường yên tĩnh và cho phép bản thân được nghỉ ngơi đầy đủ."
        ]
        return random.choice(templates)
    
    elif "tập thể dục" in advice.lower() or "vận động" in advice.lower():
        templates = [
            f"Những triệu chứng {symptoms_text} cho thấy bạn có thể đang gặp {conclusion.lower()}. Việc {advice.lower()} sẽ giúp cải thiện tâm trạng và giảm căng thẳng.",
            f"Để đối phó với {conclusion.lower()}, {advice.lower()} là một phương pháp tự nhiên và hiệu quả. Hãy bắt đầu với những bước đi nhẹ nhàng."
        ]
        return random.choice(templates)
    
    return None

def generate_creative_advice(symptoms, conclusion, original_advice):
    """Tạo advice sáng tạo bằng AI như một chuyên gia tâm lý"""
    if not tokenizer or not model:
        return None
    
    symptoms_text = ', '.join(symptoms) if isinstance(symptoms, list) else str(symptoms)
    
    # Prompt mô phỏng cách một chuyên gia tư vấn thực sự
    prompt = f"""Bạn là một chuyên gia tư vấn tâm lý giàu kinh nghiệm và thấu hiểu. Một người đang tìm đến bạn với những triệu chứng: {symptoms_text}

Tình trạng được đánh giá: {conclusion}
Phương pháp điều trị được khuyên dùng: {original_advice}

Hãy tư vấn cho họ bằng giọng điệu ấm áp, thấu hiểu và chuyên nghiệp. Giải thích tại sao những phương pháp này có thể giúp ích và động viên họ:

"""
    
    try:
        inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=450)
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=170, # ban đầu là 120 sau là 250    
                temperature=0.7,       # Tăng để tự nhiên hơn nhưng vẫn kiểm soát được
                top_k=50,              # Tăng để có nhiều lựa chọn từ hơn
                top_p=0.9, # ban đầu 0.85           # Tăng để đa dạng hơn
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id, 
                repetition_penalty=1.2,
                no_repeat_ngram_size=3  # Tránh lặp lại cụm từ
            )
        
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = result.replace(prompt, "").strip()
        
        # Làm sạch response với logic cải thiện
        response = clean_response_advanced(response)
        
        # Kiểm tra chất lượng với tiêu chí mới
        if validate_advice_quality(response, symptoms_text, original_advice):
            return response
            
    except Exception as e:
        print(f"Lỗi generate creative advice: {e}")
    
    return None

def clean_response_advanced(response):
    """Làm sạch response với logic nâng cao"""
    if not response:
        return ""
    
    # Loại bỏ các phần không mong muốn
    unwanted_patterns = [
        r'Bạn là.*?nghiệp\.?\s*',  # Loại bỏ lặp lại prompt
        r'Hãy tư vấn.*?viên họ:?\s*',  # Loại bỏ instruction
        r'^\s*[•\-\*]\s*',  # List bullets ở đầu
        r'\n\s*[•\-\*]\s*',  # List bullets trong text
    ]
    
    for pattern in unwanted_patterns:
        response = re.sub(pattern, '', response, flags=re.IGNORECASE | re.DOTALL)
    
    # Chuẩn hóa khoảng trắng và dấu câu
    response = re.sub(r'\s+', ' ', response)  # Nhiều space thành 1
    response = re.sub(r'\.+', '.', response)  # Nhiều dấu chấm thành 1
    response = re.sub(r'\?+', '?', response)  # Nhiều dấu hỏi thành 1
    
    # Loại bỏ câu không hoàn chỉnh ở cuối
    sentences = response.split('.')
    complete_sentences = []
    
    for sentence in sentences[:-1]:  # Bỏ câu cuối có thể không hoàn chỉnh
        sentence = sentence.strip()
        if len(sentence) > 10 and not sentence.startswith(('Như', 'Theo', 'Dựa vào')):
            complete_sentences.append(sentence)
    
    # Ghép lại và làm sạch cuối cùng
    result = '. '.join(complete_sentences)
    if result and not result.endswith('.'):
        result += '.'
    
    return result.strip()

def validate_advice_quality(response, symptoms_text, original_advice):
    """Kiểm tra chất lượng của advice được tạo"""
    if not response or len(response) < 50:
        return False
    
    # Kiểm tra có chứa từ khóa liên quan
    symptoms_words = symptoms_text.lower().split()
    advice_words = original_advice.lower().split()
    response_lower = response.lower()
    
    # Phải có ít nhất 1 từ liên quan đến symptoms hoặc advice
    has_relevant_content = (
        any(word in response_lower for word in symptoms_words[:3]) or  # Top 3 symptom words
        any(word in response_lower for word in advice_words[:3])       # Top 3 advice words
    )
    
    # Không được chứa các từ/cụm từ không mong muốn
    unwanted_phrases = [
        "không thể", "xin lỗi", "chatbot", "ai", "tôi không biết",
        "năng lượng âm nhạc", "bài hát", "âm thanh", "nhạc cụ"
    ]
    
    has_unwanted = any(phrase in response_lower for phrase in unwanted_phrases)
    
    # Không được có quá nhiều câu hỏi
    question_count = response.count('?')
    
    return has_relevant_content and not has_unwanted and question_count <= 2

def generate_simple_template(symptoms, conclusion, advice):
    """Template đơn giản khi mọi phương pháp khác fail"""
    symptoms_text = ', '.join(symptoms) if isinstance(symptoms, list) else str(symptoms)
    
    templates = [
        f"Tôi hiểu bạn đang trải qua {symptoms_text}. Dựa trên {conclusion.lower()}, tôi khuyên bạn {advice.lower()}. Hãy kiên nhẫn với quá trình hồi phục.",
        f"Với tình trạng {conclusion.lower()}, việc {advice.lower()} sẽ giúp bạn cảm thấy tốt hơn. Hãy thực hiện đều đặn và theo dõi sự tiến bộ của bản thân.",
        f"Những triệu chứng {symptoms_text} có thể cải thiện nếu bạn {advice.lower()}. Đây là những phương pháp đã được chứng minh hiệu quả."
    ]
    return random.choice(templates)

def generate_fallback_response(symptoms):
    """Tạo response mặc định khi không có advice"""
    if not symptoms:
        return "Tôi khuyên bạn nên nghỉ ngơi và tìm kiếm sự hỗ trợ chuyên nghiệp nếu cần."
    
    symptoms_text = ', '.join(symptoms) if isinstance(symptoms, list) else str(symptoms)
    
    # Template fallback đơn giản và an toàn
    templates = [
        f"Dựa trên {symptoms_text}, tôi khuyên bạn nghỉ ngơi đủ giấc, ăn uống lành mạnh và tập thể dục nhẹ. Đừng ngần ngại tìm sự hỗ trợ khi cần thiết.",
        f"Tôi hiểu bạn đang trải qua {symptoms_text}. Hãy tạo môi trường yên tĩnh, thực hành hít thở sâu và duy trì liên lạc với người thân.",
        f"Với tình trạng {symptoms_text}, đừng tự đặt áp lực. Hãy từng bước: điều chỉnh giấc ngủ, tham gia hoạt động yêu thích và chia sẻ cảm xúc."
    ]
    return random.choice(templates)

def get_advice_from_json(symptoms, json_path="output.json"):
    """Tìm advice từ file JSON"""
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            rules = json.load(f)
        
        for rule in rules:
            condition = rule.get("condition", "").lower()
            if any(symptom in condition for symptom in symptoms):
                return rule.get("advice", "")
    except:
        pass
    return None

# Wrapper functions để tương thích với code cũ
def get_user_friendly_advice(symptoms, conclusion, advice):
    return rewrite_advice(symptoms, conclusion, advice, for_user=True)

def get_system_advice(symptoms, conclusion, advice):
    return rewrite_advice(symptoms, conclusion, advice, for_user=False)