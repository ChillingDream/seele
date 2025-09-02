import re

from mathruler.grader import extract_boxed_content, grade_answer

def extract_answer_span(pred_str):
    """Extract the equation from the solution string."""
    # Remove everything before the first "Assistant:"
    pred_str = pred_str.split('\n')[-1]

    answer_pattern = r'<answer>(.*?)</answer>'
    match = re.finditer(answer_pattern, pred_str)
    matches = list(match)
    if matches:
        final_answer = matches[-1].group(1).strip()
    else:
        final_answer = None
    return final_answer

def math_format_reward(predict_str: str) -> float:
    pattern = re.compile(r"^(.+)</think>(.*)<answer>(.+)</answer>", re.DOTALL)
    format_match = re.fullmatch(pattern, predict_str)
    if not format_match:
        return 0.0
    return 1.0

def zero_reward(predict_str: str) -> float:
    return 0.0

def math_acc_reward(predict_str: str, ground_truth: str) -> float:
    answer = extract_answer_span(predict_str)
    if answer is None:
        return 0.0
    if r'\box' in answer:
        answer = extract_boxed_content(answer)
    return 1.0 if grade_answer(answer, ground_truth) else 0.0

def math_compute_score(data_source, solution_str, ground_truth, extra_info=None) -> float:
    return 0.9 * math_acc_reward(solution_str, ground_truth) + 0.1 * math_format_reward(solution_str)

def math_acc_score(data_source, solution_str, ground_truth, extra_info=None) -> float:
    return math_acc_reward(solution_str, ground_truth)
