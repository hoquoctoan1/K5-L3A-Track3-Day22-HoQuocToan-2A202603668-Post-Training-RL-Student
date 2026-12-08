"""Split tasks and calibrate offline group sampling."""

from collections import deque
import json
import math

from rlvr.prompting import prompt_hash

# ==============================================================================
# TODO 1 (expr_fingerprint) - Danh sách các hàm đã tạo, đầu vào và đầu ra:
#
# 1. _tokenize_expr(expr: str) -> list[int | str]
#    - Đầu vào : expr (str) - chuỗi biểu thức số học thô.
#    - Đầu ra  : danh sách token gồm số nguyên (int) và ký hiệu '(', ')', '+', '-', '*'.
#                Ném ValueError nếu biểu thức rỗng, sai cú pháp hoặc ngoài miền.
#
# 2. _canonical_node(op: str, left: str, right: str) -> str
#    - Đầu vào : op ('+', '-', '*'), left (str), right (str) là 2 nhánh đã chuẩn hóa.
#    - Đầu ra  : chuỗi "({left}{op}{right})"; nếu op là '+' hoặc '*' thì sắp xếp
#                left, right theo thứ tự từ điển trước khi ghép.
#
# 3. expr_fingerprint(expr: str) -> str (gồm các hàm con parse_factor, parse_term, parse_expr)
#    - Đầu vào : expr (str) - biểu thức số nguyên (+, -, *, ngoặc tròn, khoảng trắng).
#    - Đầu ra  : chuỗi fingerprint chuẩn hóa (bỏ khoảng trắng, chuẩn hóa int, bọc ngoặc).
#                Ném TypeError nếu không phải str; ValueError nếu sai cú pháp/toán tử.
#    - Các hàm con bên trong (không tham số, đọc biến tokens và pos):
#      * parse_factor() -> str : xử lý ngoặc (...) hoặc số nguyên int -> str.
#      * parse_term()   -> str : xử lý phép nhân '*' (kết hợp trái) -> chuỗi chuẩn hóa.
#      * parse_expr()   -> str : xử lý phép '+', '-' (kết hợp trái) -> chuỗi chuẩn hóa.
# ==============================================================================


def _tokenize_expr(expr: str) -> list[int | str]:
    """Tokenize an integer arithmetic expression into ints, operators, and parens."""
    tokens: list[int | str] = []
    i, n = 0, len(expr)
    expect_operand = True
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if expect_operand:
            if ch == "(":
                tokens.append("(")
                i += 1
            elif "0" <= ch <= "9" or (ch == "-" and i + 1 < n and "0" <= expr[i + 1] <= "9"):
                j = i + (2 if ch == "-" else 1)
                while j < n and "0" <= expr[j] <= "9":
                    j += 1
                tokens.append(int(expr[i:j]))
                i = j
                expect_operand = False
            else:
                raise ValueError(f"Biểu thức không hợp lệ tại vị trí {i}.")
        elif ch in {"+", "-", "*"}:
            tokens.append(ch)
            i += 1
            expect_operand = True
        elif ch == ")":
            tokens.append(")")
            i += 1
        else:
            raise ValueError(f"Biểu thức không hợp lệ tại vị trí {i}.")
    if expect_operand:
        raise ValueError("Biểu thức rỗng hoặc thiếu toán hạng.")
    return tokens


def _canonical_node(op: str, left: str, right: str) -> str:
    """Format a binary expression node in canonical parenthesized form."""
    if op in {"+", "*"} and left > right:
        left, right = right, left
    return f"({left}{op}{right})"


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("Biểu thức phải là str.")
    tokens = _tokenize_expr(expr)
    pos = 0

    def parse_factor() -> str:
        nonlocal pos
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            inner = parse_expr()
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError("Thiếu ngoặc đóng.")
            pos += 1
            return inner
        if isinstance(tok, int):
            pos += 1
            return str(tok)
        raise ValueError("Kỳ vọng số nguyên hoặc ngoặc mở.")

    def parse_term() -> str:
        nonlocal pos
        left = parse_factor()
        while pos < len(tokens) and tokens[pos] == "*":
            pos += 1
            left = _canonical_node("*", left, parse_factor())
        return left

    def parse_expr() -> str:
        nonlocal pos
        left = parse_term()
        while pos < len(tokens):
            op = tokens[pos]
            if not isinstance(op, str) or op not in {"+", "-"}:
                break
            pos += 1
            left = _canonical_node(op, left, parse_term())
        return left

    result = parse_expr()
    if pos != len(tokens):
        raise ValueError("Dư ký tự hoặc ngoặc đóng không khớp.")
    return result


# ==============================================================================
# TODO 2 (build_splits) - Tác dụng, đầu vào và đầu ra của khối:
#
# 1. _prepare_split_row(row: dict, heldout_set: set[str])
#    - Tác dụng : Kiểm tra hợp lệ một dòng dữ liệu, tính fingerprint/prompt_hash/JSON
#                 chuẩn và tạo khóa sắp xếp ưu tiên.
#    - Đầu vào  : row (dict chứa id, family, expr, prompt, split), heldout_set (set[str]).
#    - Đầu ra   : tuple (sort_key, fingerprint, p_hash, target_split, row);
#                 ném ValueError nếu cấu trúc hoặc split sai.
#
# 2. build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]
#    - Tác dụng : Chia các bài toán vào train_pool, dev, heldout theo họ bài, sắp xếp
#                 theo id tăng dần và loại bỏ các bài trùng (id, prompt SHA-256, fingerprint).
#    - Đầu vào  : rows (list[dict]), heldout_families (tuple[str, ...]).
#    - Đầu ra   : dict có 3 khóa {"train_pool": [...], "dev": [...], "heldout": [...]};
#                 ném ValueError nếu dữ liệu hoặc split sai.
# ==============================================================================

_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _prepare_split_row(
    row: dict,
    heldout_set: set[str],
) -> tuple[tuple[str, int, int, str], str, str, str, dict]:
    """Validate one task row and return its sort key, keys for dedup, target split, and row."""
    if not isinstance(row, dict):
        raise ValueError("Mỗi phần tử trong rows phải là dict.")
    row_id = row.get("id")
    family = row.get("family")
    expr = row.get("expr")
    prompt = row.get("prompt")
    raw_split = row.get("split")

    if not isinstance(row_id, str) or not row_id.strip():
        raise ValueError("Trường id phải là str khác rỗng.")
    if not isinstance(family, str) or not family.strip():
        raise ValueError("Trường family phải là str khác rỗng.")
    if not isinstance(expr, str):
        raise ValueError("Trường expr phải là str.")
    if not isinstance(prompt, list) or not prompt or not all(isinstance(m, dict) for m in prompt):
        raise ValueError("Trường prompt phải là danh sách message không rỗng.")
    if raw_split not in _SPLIT_PRIORITY:
        raise ValueError(f"Split không hợp lệ: {raw_split!r}.")

    target_split = "heldout" if family in heldout_set else raw_split
    if family not in heldout_set and target_split == "heldout":
        raise ValueError(f"Họ {family!r} không thuộc heldout_families nhưng có split='heldout'.")

    fingerprint = expr_fingerprint(expr)
    try:
        p_hash = prompt_hash(prompt)
        canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
    except TypeError as error:
        raise ValueError("Dữ liệu dòng không thể tuần tự hóa JSON.") from error

    sort_key = (row_id, _SPLIT_PRIORITY[target_split], _SPLIT_PRIORITY[raw_split], canonical_json)
    return sort_key, fingerprint, p_hash, target_split, row


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là danh sách dict.")
    if isinstance(heldout_families, (str, bytes)) or not hasattr(heldout_families, "__iter__"):
        raise ValueError("heldout_families phải là tuple/iterable các tên họ bài.")
    heldout_set: set[str] = set()
    for family in heldout_families:
        if not isinstance(family, str) or not family.strip():
            raise ValueError("Tên họ trong heldout_families phải là str khác rỗng.")
        heldout_set.add(family)

    prepared = [_prepare_split_row(row, heldout_set) for row in rows]
    prepared.sort(key=lambda item: item[0])

    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    seen_fps: set[str] = set()

    for sort_key, fingerprint, p_hash, target_split, row in prepared:
        row_id = sort_key[0]
        if row_id in seen_ids or p_hash in seen_hashes or fingerprint in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_hashes.add(p_hash)
        seen_fps.add(fingerprint)
        splits[target_split].append(row)

    return splits


# ==============================================================================
# TODO 3 (zero_std_prob) - Tác dụng, đầu vào và đầu ra của khối:
#
# - Tác dụng : Tính xác suất cả nhóm G mẫu rơi vào trạng thái zero-std (toàn đúng
#              hoặc toàn sai) theo mô hình G phép thử Bernoulli độc lập.
# - Đầu vào  : p (int | float hữu hạn, không phải bool, 0 <= p <= 1),
#              G (int, không phải bool, G >= 1).
# - Đầu ra   : float là p**G + (1 - p)**G; ném ValueError nếu ngoài miền/sai kiểu.
# ==============================================================================
def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError(f"p phải là số hữu hạn trong [0, 1], nhận {p!r}.")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError(f"G phải là int >= 1, nhận {G!r}.")
    if G == 1 or p == 0.0 or p == 1.0:
        return 1.0
    return float(p**G + (1.0 - p) ** G)


# ==============================================================================
# TODO 4 (select_training_ids) - Tác dụng, đầu vào và đầu ra của khối:
#
# 1. _parse_passrates(passrates: list[dict]) -> list[tuple[str, str, int]]
#    - Tác dụng : Kiểm tra hợp lệ từng dòng passrate (id duy nhất, family khác rỗng,
#                 c trong [0, 8], trường "n" nếu có phải bằng 8) và chuẩn hóa danh sách.
#    - Đầu vào  : passrates (list[dict]).
#    - Đầu ra   : list[(id, family, c)]; ném ValueError nếu sai cấu trúc hoặc trùng id.
#
# 2. select_training_ids(passrates, n=240, lo=1, hi=7, per_family=True) -> list[str]
#    - Tác dụng : Lọc các bài có lo <= c <= hi, xếp ưu tiên gần c=4 nhất rồi chọn
#                 đủ n ID (theo thứ tự hoặc round-robin cân bằng theo họ bài).
#    - Đầu vào  : passrates (list[dict]), n (int >= 0), lo/hi (int, 0 <= lo <= hi <= 8),
#                 per_family (bool).
#    - Đầu ra   : list[str] gồm n ID theo thứ tự chọn; ném ValueError nếu thiếu/sai miền.
# ==============================================================================
def _parse_passrates(passrates: list[dict]) -> list[tuple[str, str, int]]:
    """Validate passrate rows and return normalized (id, family, c) tuples."""
    if not isinstance(passrates, (list, tuple)):
        raise ValueError("passrates phải là danh sách dict.")
    seen_ids: set[str] = set()
    parsed: list[tuple[str, str, int]] = []
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong passrates phải là dict.")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError("Trường id phải là str khác rỗng.")
        if row_id in seen_ids:
            raise ValueError(f"ID bị lặp trong passrates: {row_id!r}.")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("Trường family phải là str khác rỗng.")
        if isinstance(c, bool) or not isinstance(c, int) or not (0 <= c <= 8):
            raise ValueError(f"Trường c phải là int trong [0, 8], nhận {c!r}.")
        if "n" in row:
            n_val = row["n"]
            if isinstance(n_val, bool) or not isinstance(n_val, int) or n_val != 8:
                raise ValueError(f"Trường n nếu có phải bằng 8, nhận {n_val!r}.")
        seen_ids.add(row_id)
        parsed.append((row_id, family, c))
    return parsed


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(f"n phải là int >= 0, nhận {n!r}.")
    if (isinstance(lo, bool) or not isinstance(lo, int)
            or isinstance(hi, bool) or not isinstance(hi, int)
            or not (0 <= lo <= hi <= 8)):
        raise ValueError(f"lo và hi phải là int thỏa 0 <= lo <= hi <= 8, nhận {(lo, hi)!r}.")
    if not isinstance(per_family, bool):
        raise ValueError(f"per_family phải là bool, nhận {per_family!r}.")

    parsed = _parse_passrates(passrates)
    eligible = sorted(
        (item for item in parsed if lo <= item[2] <= hi),
        key=lambda item: (abs(item[2] - 4), item[0]),
    )
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} dòng đủ điều kiện, nhỏ hơn n={n}.")
    if n == 0:
        return []
    if not per_family:
        return [row_id for row_id, _, _ in eligible[:n]]

    by_family: dict[str, deque[str]] = {}
    for row_id, family, _ in eligible:
        by_family.setdefault(family, deque()).append(row_id)

    family_names = sorted(by_family)
    selected: list[str] = []
    while len(selected) < n:
        for family in family_names:
            queue = by_family[family]
            if queue:
                selected.append(queue.popleft())
                if len(selected) == n:
                    break
    return selected


# ==============================================================================
# TODO 5 (predict_zero_std) - Tác dụng, đầu vào và đầu ra của khối:
#
# - Tác dụng : Tính trung bình xác suất zero-std dự đoán cho danh sách ID
#              bài toán dựa trên số lần đúng c/8 của từng bài.
# - Đầu vào  : passrates (list[dict]), ids (list[str] không lặp, có trong passrates),
#              G (int >= 1, không phải bool).
# - Đầu ra   : float là trung bình zero_std_prob(c / 8, G) (0.0 nếu ids rỗng);
#              ném ValueError nếu thiếu/lặp ID hoặc sai miền dữ liệu.
# ==============================================================================
def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError(f"G phải là int >= 1, nhận {G!r}.")
    if not isinstance(ids, (list, tuple)):
        raise ValueError("ids phải là danh sách str.")

    c_by_id = {row_id: c for row_id, _, c in _parse_passrates(passrates)}
    seen_requested: set[str] = set()
    for task_id in ids:
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("Mỗi phần tử trong ids phải là str khác rỗng.")
        if task_id in seen_requested:
            raise ValueError(f"ID bị lặp trong ids: {task_id!r}.")
        if task_id not in c_by_id:
            raise ValueError(f"Không tìm thấy ID trong passrates: {task_id!r}.")
        seen_requested.add(task_id)

    if not ids:
        return 0.0
    total = sum(zero_std_prob(c_by_id[task_id] / 8, G) for task_id in ids)
    return total / len(ids)
