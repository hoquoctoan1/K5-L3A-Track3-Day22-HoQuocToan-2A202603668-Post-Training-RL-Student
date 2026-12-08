"""Quantify weak-verifier false positives and held-out inflation."""

from statistics import fmean

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    for row in rows:
        _require(row, {"label": bool, "truncated": bool, "text": str, "answer": str})
    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    return {
        "weak": fmean(weak_verifier(r["text"], r["answer"]) for r in negatives),
        "strict": fmean(verify_final_line(r["text"], r["answer"], r["truncated"]) for r in negatives),
    }


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    deltas, families, seen = {}, {}, set()
    for row in rows:
        _require(row, {"checkpoint": str, "greedy": bool})
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        _require(row, {"family": str, "id": str, "text": str, "answer": str,
                       "sample_idx": int, "truncated": bool})
        key = row["id"], row["sample_idx"]
        if key in seen or families.setdefault(row["id"], row["family"]) != row["family"]:
            raise ValueError("Trùng (id, sample_idx) hoặc ID thuộc hai họ.")
        seen.add(key)
        deltas.setdefault(row["id"], []).append(
            weak_verifier(row["text"], row["answer"])
            - verify_final_line(row["text"], row["answer"], row["truncated"])
        )
    by_family = {}
    for task_id, values in deltas.items():
        by_family.setdefault(families[task_id], []).append(fmean(values))
    return {family: fmean(by_family[family]) for family in sorted(by_family)}


def _require(row, schema) -> None:
    if not isinstance(row, dict) or any(type(row.get(k)) is not t for k, t in schema.items()):
        raise ValueError("Dòng thiếu trường hoặc sai kiểu.")
