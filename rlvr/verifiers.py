"""Integer and final-line verifiers."""

import re

_C0_INT_RE = re.compile(r"0|-?[1-9][0-9]*")


# ==============================================================================
# Khối trợ giúp _is_canonical_c0:
# - Tác dụng : Kiểm tra chuỗi có đúng định dạng số nguyên ASCII chuẩn C0 không
#              ("0" hoặc "-"?[1-9][0-9]*; không '+' hay '0' đầu hay '-0').
# - Đầu vào  : value (str).
# - Đầu ra   : bool (True nếu hợp lệ chuẩn C0, False nếu ngược lại).
# ==============================================================================
def _is_canonical_c0(value: str) -> bool:
    """Return True if value is a canonical C0 ASCII integer string."""
    return bool(_C0_INT_RE.fullmatch(value))


def weak_verifier(text: str, answer: str) -> float:
    numbers = re.findall(r"-?[0-9]+", text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


# ==============================================================================
# Khối verify_integer (hợp đồng C0):
# - Tác dụng : So sánh toàn chuỗi text (sau khi strip hai đầu) với answer theo chuẩn C0.
# - Đầu vào  : text (str), answer (str số nguyên ASCII chuẩn không whitespace).
# - Đầu ra   : float (1.0 nếu khớp chuẩn C0, 0.0 nếu sai hoặc sai kiểu).
# ==============================================================================
def verify_integer(text: str, answer: str) -> float:
    """Chấm hợp đồng C0, xem slide 70.

    Bỏ whitespace Unicode ở hai đầu text. Chấp nhận đúng một chuỗi
    số nguyên ASCII chuẩn gồm 0 hoặc dấu trừ tùy chọn và chữ số đầu từ
    1 đến 9. Không chấp nhận dấu cộng, số 0 đầu, -0 hoặc whitespace
    bên trong. answer phải là str chuẩn nguyên, không có whitespace.
    So đúng chuỗi chuẩn với answer. Trả float 1.0 nếu đúng, 0.0 nếu
    còn lại, kể cả text/answer không phải str. Ví dụ 012 so với 12 cho 0.0.
    """
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    if not _is_canonical_c0(answer):
        return 0.0
    stripped = text.strip()
    return 1.0 if _is_canonical_c0(stripped) and stripped == answer else 0.0


# ==============================================================================
# Khối parse_final_line (đọc hợp đồng C1):
# - Tác dụng : Tách dòng bỏ dòng trống ở cuối, kiểm tra duy nhất 1 dòng nhãn "Đáp số:"
#              và dòng cuối đúng mẫu "Đáp số: <số nguyên chuẩn C0>".
# - Đầu vào  : text (str).
# - Đầu ra   : int nếu hợp lệ, None nếu sai định dạng/sai kiểu/không ép int được.
# ==============================================================================
def parse_final_line(text: str) -> int | None:
    """Đọc định dạng C1 và trả int hoặc None, xem slide 70 và 73.

    Tách text bằng splitlines và bỏ qua dòng chỉ có whitespace khi tìm
    dòng cuối. Dòng cuối phải bắt đầu ở cột đầu bằng đúng nhãn Đáp số,
    dấu hai chấm, một dấu cách ASCII và đúng một số nguyên ASCII chuẩn
    theo C0. Không trim dòng này. Chỉ một dòng được bắt đầu bằng nhãn
    Đáp số: sau khi bỏ whitespace đầu dòng, kể cả dòng nhãn sai dạng.
    Text không phải str, thiếu dòng cuối hợp lệ hoặc giá trị không chuyển
    được thành int cho None. Ví dụ 'Tính 7 + 5.\nĐáp số: 12\n' trả 12.
    """
    if not isinstance(text, str):
        return None
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return None
    if sum(1 for line in lines if line.lstrip().startswith("Đáp số:")) != 1:
        return None
    last_line = lines[-1]
    prefix = "Đáp số: "
    if not last_line.startswith(prefix):
        return None
    payload = last_line[len(prefix):]
    if not _is_canonical_c0(payload):
        return None
    try:
        return int(payload)
    except ValueError:
        return None


# ==============================================================================
# Khối verify_final_line (chấm hợp đồng C1):
# - Tác dụng : Chấm điểm 1.0 khi parse_final_line khớp answer chuẩn C0 và không bị cắt.
# - Đầu vào  : text (str), answer (str chuẩn C0), truncated (bool).
# - Đầu ra   : float (1.0 nếu đúng và truncated=False, ngược lại 0.0).
# ==============================================================================
def verify_final_line(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm hợp đồng C1, xem slide 70 và 73.

    Nhận text, answer str nguyên chuẩn C0 và truncated kiểu bool. Trả
    float 1.0 khi parse_final_line trả giá trị khớp answer và truncated
    là False. Hợp đồng sai, đối số sai kiểu, answer không chuẩn hoặc
    truncated=True nhận 0.0. Ví dụ 'Đáp số: 12' với answer '12' và
    truncated=True nhận 0.0.
    """
    if (not isinstance(text, str) or not isinstance(answer, str)
            or not isinstance(truncated, bool)):
        return 0.0
    if truncated or not _is_canonical_c0(answer):
        return 0.0
    value = parse_final_line(text)
    if value is None:
        return 0.0
    try:
        return 1.0 if str(value) == answer else 0.0
    except ValueError:
        return 0.0


# ==============================================================================
# Khối is_truncated (kiểm tra cắt ngang theo token ID):
# - Tác dụng : Kiểm tra chuỗi token ID có chạm/vượt max_len mà không chứa eos_token_id.
# - Đầu vào  : completion_ids (list[int >= 0]), eos_token_id (int >= 0), max_len (int >= 1).
# - Đầu ra   : bool (True nếu bị cắt ngang, False nếu không); ném ValueError nếu sai kiểu/miền.
# ==============================================================================
def is_truncated(completion_ids: list[int], eos_token_id: int, max_len: int) -> bool:
    """Xét completion thô đã cắt padding sau EOS, xem slide 64.

    completion_ids là list token ID kiểu int không âm, eos_token_id là
    int không âm, max_len là int dương. Không nhận bool làm token ID,
    EOS hoặc giới hạn. Dữ liệu ngoài miền gây ValueError. Trả bool True
    nếu độ dài ≥ max_len và thiếu EOS ở mọi vị trí. List rỗng trả False.
    Ví dụ [0, 0] với EOS 1 và max_len=2 trả True, [0, 1] trả False.
    """
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list.")
    for token_id in completion_ids:
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError(f"Token ID không hợp lệ: {token_id!r}.")
    if isinstance(eos_token_id, bool) or not isinstance(eos_token_id, int) or eos_token_id < 0:
        raise ValueError(f"eos_token_id phải là int >= 0, nhận {eos_token_id!r}.")
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError(f"max_len phải là int >= 1, nhận {max_len!r}.")
    return len(completion_ids) >= max_len and eos_token_id not in completion_ids
