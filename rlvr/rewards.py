"""Conversational reward callbacks for TRL."""


from rlvr.verifiers import parse_final_line, verify_final_line


# ==============================================================================
# Các hàm trợ giúp kiểm tra completion & token ID:
# 1. _extract_completion_texts(completions) -> list[str]
#    - Tác dụng : Kiểm tra cấu trúc danh sách completion hội thoại (mỗi phần tử là
#                 list 1 dict chứa "content" kiểu str) và trích xuất nội dung text.
#    - Đầu vào  : completions (list[list[dict]]).
#    - Đầu ra   : list[str]; ném ValueError nếu sai cấu trúc hoặc sai kiểu.
#
# 2. _validate_token_ids(ids) -> None
#    - Tác dụng : Kiểm tra danh sách token ID là list các int >= 0 (không nhận bool).
#    - Đầu vào  : ids (list[int]).
#    - Đầu ra   : None; ném ValueError nếu không hợp lệ.
# ==============================================================================
def _extract_completion_texts(completions) -> list[str]:
    """Validate conversational completion structure and extract text contents."""
    if not isinstance(completions, list):
        raise ValueError("completions phải là list.")
    texts: list[str] = []
    for item in completions:
        if not isinstance(item, list) or len(item) != 1 or not isinstance(item[0], dict):
            raise ValueError("Mỗi completion phải là list gồm đúng 1 dict message.")
        content = item[0].get("content")
        if not isinstance(content, str):
            raise ValueError("Trường content của message phải là str.")
        texts.append(content)
    return texts


def _validate_token_ids(ids) -> None:
    """Validate that ids is a list of non-negative ints (excluding bool)."""
    if not isinstance(ids, list):
        raise ValueError("Mỗi phần tử trong completion_ids phải là list.")
    for token_id in ids:
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError(f"Token ID không hợp lệ: {token_id!r}.")


# ==============================================================================
# Khối correctness_reward:
# - Tác dụng : Chấm điểm C1 (0.0 hoặc 1.0) cho từng mẫu trong batch, có kiểm tra
#              bị cắt ngang theo max_len và tập token EOS.
# - Đầu vào  : completions, answer (list[str]), completion_ids (list[list[int]]),
#              kwargs tùy chọn (max_len=128, eos_token_id=None, eos_token_ids=None).
# - Đầu ra   : list[float] cùng thứ tự batch; ném ValueError nếu lệch độ dài/sai kiểu.
# ==============================================================================
def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    texts = _extract_completion_texts(completions)
    if not isinstance(answer, list) or not isinstance(completion_ids, list):
        raise ValueError("answer và completion_ids phải là list.")
    if not (len(texts) == len(answer) == len(completion_ids)):
        raise ValueError("completions, answer và completion_ids phải cùng độ dài.")

    max_len = kwargs.get("max_len", 128)
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError(f"max_len phải là int >= 1, nhận {max_len!r}.")

    eos_set: set[int] = set()
    eos_single = kwargs.get("eos_token_id", None)
    if eos_single is not None:
        if isinstance(eos_single, bool) or not isinstance(eos_single, int) or eos_single < 0:
            raise ValueError(f"eos_token_id không hợp lệ: {eos_single!r}.")
        eos_set.add(eos_single)

    eos_multi = kwargs.get("eos_token_ids", None)
    if eos_multi is not None:
        if not isinstance(eos_multi, (list, tuple)):
            raise ValueError("eos_token_ids phải là list hoặc None.")
        for eos_id in eos_multi:
            if isinstance(eos_id, bool) or not isinstance(eos_id, int) or eos_id < 0:
                raise ValueError(f"Phần tử trong eos_token_ids không hợp lệ: {eos_id!r}.")
            eos_set.add(eos_id)

    scores: list[float] = []
    for text, ans, ids in zip(texts, answer, completion_ids):
        _validate_token_ids(ids)
        has_eos = any(tid in eos_set for tid in ids) if eos_set else False
        truncated = len(ids) >= max_len and not has_eos
        scores.append(verify_final_line(text, ans, truncated))
    return scores


# ==============================================================================
# Khối format_reward:
# - Tác dụng : Chấm điểm định dạng hợp đồng C1 (0.1 nếu parse được dòng cuối, 0.0 nếu không).
# - Đầu vào  : completions (list[list[dict]]), bỏ qua mọi kwargs dư.
# - Đầu ra   : list[float] cùng thứ tự batch; ném ValueError nếu sai cấu trúc completion.
# ==============================================================================
def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    texts = _extract_completion_texts(completions)
    return [0.1 if parse_final_line(text) is not None else 0.0 for text in texts]


# ==============================================================================
# Khối overlong_penalty:
# - Tác dụng : Tính phạt mềm độ dài tuyến tính trong vùng cache trước max_len cho DAPO.
# - Đầu vào  : completion_ids (list[list[int]]), max_len (int >= 1), cache (1 <= cache <= max_len).
# - Đầu ra   : list[float] trong đoạn [-1.0, 0.0]; ném ValueError nếu dữ liệu ngoài miền.
# ==============================================================================
def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError(f"max_len phải là int >= 1, nhận {max_len!r}.")
    if isinstance(cache, bool) or not isinstance(cache, int) or not (1 <= cache <= max_len):
        raise ValueError(f"cache phải là int trong [1, {max_len}], nhận {cache!r}.")
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list.")

    start = max_len - cache
    penalties: list[float] = []
    for ids in completion_ids:
        _validate_token_ids(ids)
        length = len(ids)
        if length <= start:
            penalties.append(0.0)
        elif length >= max_len:
            penalties.append(-1.0)
        else:
            penalties.append((start - length) / cache)
    return penalties
