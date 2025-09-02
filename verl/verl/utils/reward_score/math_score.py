import re

from mathruler.grader import extract_boxed_content, grade_answer

def extract_answer_span(pred_str):
    """Extract the equation from the solution string."""
    # Remove everything before the first "Assistant:"
    if "Assistant:" in pred_str:
        pred_str = pred_str.split("Assistant:", 1)[1]
    elif "<|im_start|>assistant" in pred_str:
        pred_str = pred_str.split("<|im_start|>assistant", 1)[1]
    else:
        return None
    pred_str = pred_str.split('\n')[-1]

    answer_pattern = r'<answer>(.*?)</answer>'
    match = re.finditer(answer_pattern, pred_str)
    matches = list(match)
    if matches:
        final_answer = matches[-1].group(1).strip()
    else:
        final_answer = None
    return final_answer

def detect_repetition(predict_str: str) -> bool:
    paragraphs = predict_str.split("\n")
    paragraphs = [para for para in paragraphs if re.search(r"[\w\u4e00-\u9fff]{2,}", para)]
    for i in range(len(paragraphs) - 1):
        if paragraphs[i] == paragraphs[i + 1]:
            return True
    for i in range(len(paragraphs) - 3):
        if paragraphs[i] == paragraphs[i + 2] and paragraphs[i + 1] == paragraphs[i + 3]:
            return True
    return False

def math_format_reward(predict_str: str) -> float:
    pattern = re.compile(r"<think>(.+)</think>(.*\\boxed\{.*\}.*)", re.DOTALL)
    format_match = re.fullmatch(pattern, predict_str)
    if not format_match:
        return 0.0
    for i in [1, 2]:
        if detect_repetition(format_match.group(i)):
            return 0.0
    thinking_content = format_match.group(1)
    if len(thinking_content.split()) * 2 < len(predict_str.split()):
        return 0.0
    return 1.0

def zero_reward(predict_str: str) -> float:
    return 0.0

def math_acc_reward(predict_str: str, ground_truth: str) -> float:
    answer = extract_boxed_content(predict_str)
    return 1.0 if grade_answer(answer, ground_truth) else 0.0

def math_compute_score(data_source, solution_str, ground_truth, extra_info=None) -> float:
    return 0.9 * math_acc_reward(solution_str, ground_truth) + 0.1 * math_format_reward(solution_str)

def math_acc_score(data_source, solution_str, ground_truth, extra_info=None) -> float:
    return math_acc_reward(solution_str, ground_truth)