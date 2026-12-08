"""Pass-at-k and paired, family-stratified intervals."""

import random
from math import comb, isfinite
from statistics import fmean


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if any(type(v) is not int for v in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần int với 1 <= k <= n và 0 <= c <= n.")
    # comb(n - c, k) bằng 0 khi n - c < k, nên không cần tách nhánh.
    return float(1 - comb(n - c, k) / comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not all(isinstance(d, dict) for d in (a, b, families)):
        raise ValueError("a, b, families phải là dict.")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("Ba dict cần cùng tập ID khác rỗng.")
    if any(not _is_text(key) or not _is_text(families[key]) for key in a):
        raise ValueError("ID và tên họ phải là str khác rỗng.")
    if any(type(v) not in (int, float) or not isfinite(v) for d in (a, b) for v in d.values()):
        raise ValueError("a và b phải chứa số hữu hạn.")
    if type(iters) is not int or iters < 1 or type(seed) is not int:
        raise ValueError("iters là int dương, seed là int.")
    groups = {}
    for key in sorted(a):
        groups.setdefault(families[key], []).append(a[key] - b[key])
    strata = [groups[name] for name in sorted(groups)]
    rng = random.Random(seed)
    means = sorted(
        fmean(deltas[rng.randrange(len(deltas))] for deltas in strata for _ in deltas)
        for _ in range(iters)
    )
    # Số nguyên để ceil(p * iters) không lệch vì sai số float (p = 25/1000, 975/1000).
    lo, hi = (means[(p * iters + 999) // 1000 - 1] for p in (25, 975))
    return fmean(delta for deltas in strata for delta in deltas), lo, hi


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    k_list = tuple(k_list)
    if any(type(k) is not int or k < 1 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list gồm int dương không trùng.")
    pairs, seen = {}, set()
    for row in rows:
        _check_row(row)
        key = row["checkpoint"], row["id"]
        if (*key, row["sample_idx"]) in seen:
            raise ValueError("Trùng sample_idx trong cặp checkpoint và id.")
        seen.add((*key, row["sample_idx"]))
        pairs.setdefault(key, []).append(row)
    for group in pairs.values():
        sampled = sum(not row["greedy"] for row in group)
        if len({row["family"] for row in group}) != 1 or len(group) - sampled != 1:
            raise ValueError("Mỗi cặp cần một họ và đúng một greedy.")
        if sampled < max(k_list, default=1):
            raise ValueError("Không đủ mẫu thường cho k_list.")

    def stats(groups):
        flat = [row for group in groups for row in group]
        result = {}
        for k in k_list:
            result[f"pass_at_{k}"] = fmean(
                pass_at_k(len(s), sum(row["correct"] for row in s), k)
                for s in ([row for row in group if not row["greedy"]] for group in groups)
            )
        result["greedy_accuracy"] = fmean(row["correct"] for row in flat if row["greedy"])
        result["format_rate"] = fmean(row["formatted"] for row in flat)
        result["truncation_rate"] = fmean(row["truncated"] for row in flat)
        result["mean_length"] = fmean(row["length"] for row in flat)
        return result

    summaries = {}
    for checkpoint in sorted({name for name, _ in pairs}):
        groups = [group for (name, _), group in sorted(pairs.items()) if name == checkpoint]
        families = sorted({group[0]["family"] for group in groups})
        summaries[checkpoint] = stats(groups) | {"by_family": {
            family: stats([g for g in groups if g[0]["family"] == family]) for family in families
        }}
    return summaries


def _is_text(value) -> bool:
    return isinstance(value, str) and bool(value)


def _check_row(row) -> None:
    if not (
        isinstance(row, dict)
        and all(_is_text(row.get(key)) for key in ("checkpoint", "family", "id"))
        and all(type(row.get(key)) is bool for key in ("greedy", "formatted", "truncated"))
        and all(type(row.get(key)) is int and row[key] >= 0
                for key in ("sample_idx", "length", "correct"))
        and row["correct"] <= 1
    ):
        raise ValueError("Dòng sai schema hoặc ngoài miền.")
