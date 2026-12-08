"""Scalar exercises for grouped policy objectives."""

import math


# ==============================================================================
# Các hàm trợ giúp kiểm tra số thực hữu hạn & tính độ lệch chuẩn mẫu:
# 1. _is_finite_number(value) -> bool
#    - Tác dụng : Kiểm tra value là int/float hữu hạn và không phải bool.
#    - Đầu vào  : value (bất kỳ).
#    - Đầu ra   : bool.
#
# 2. _sample_std(values: list[float]) -> float
#    - Tác dụng : Tính độ lệch chuẩn mẫu (chia cho N - 1; trả 0.0 nếu N <= 1).
#    - Đầu vào  : values (list[float]).
#    - Đầu ra   : float.
# ==============================================================================
def _is_finite_number(value) -> bool:
    """Return True if value is a finite int/float (excluding bool)."""
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _sample_std(values: list[float]) -> float:
    """Compute sample standard deviation (N - 1 denominator; 0.0 for N <= 1)."""
    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(variance)


# ==============================================================================
# Khối group_advantages:
# - Tác dụng : Tính advantage theo từng nhóm G phần tử (trừ mean nhóm, chia std mẫu
#              theo scale + eps) và đếm tỷ lệ nhóm zero-std (std <= 1e-8).
# - Đầu vào  : rewards (list[float] hữu hạn), G (int >= 1, len(rewards) % G == 0),
#              scale ('group' | 'batch' | 'none'), eps (float >= 0 hữu hạn).
# - Đầu ra   : tuple(list[float] advantages, float tỷ lệ nhóm zero-std);
#              ném ValueError nếu tham số/dữ liệu ngoài miền.
# ==============================================================================
def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list):
        raise ValueError("rewards phải là list.")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError(f"G phải là int >= 1, nhận {G!r}.")
    if scale not in {"group", "batch", "none"}:
        raise ValueError(f"scale không hợp lệ: {scale!r}.")
    if not _is_finite_number(eps) or eps < 0:
        raise ValueError(f"eps phải là số hữu hạn >= 0, nhận {eps!r}.")
    if any(not _is_finite_number(r) for r in rewards):
        raise ValueError("Mỗi phần tử trong rewards phải là số hữu hạn.")
    if len(rewards) % G != 0:
        raise ValueError(f"Độ dài rewards ({len(rewards)}) phải là bội của G={G}.")

    if not rewards:
        return ([], 0.0)

    float_rewards = [float(r) for r in rewards]
    batch_std = _sample_std(float_rewards) if scale == "batch" else 0.0
    eps_f = float(eps)

    advantages: list[float] = []
    zero_std_count = 0
    num_groups = len(float_rewards) // G

    for start in range(0, len(float_rewards), G):
        group = float_rewards[start : start + G]
        mean_g = sum(group) / G
        std_g = _sample_std(group)
        ref_std = batch_std if scale == "batch" else std_g
        if ref_std <= 1e-8:
            zero_std_count += 1
        denom = 1.0 if scale == "none" else (ref_std + eps_f)
        for value in group:
            advantages.append(0.0 if denom == 0.0 else (value - mean_g) / denom)

    return (advantages, zero_std_count / num_groups)


# ==============================================================================
# Khối clipped_token_loss:
# - Tác dụng : Tính surrogate loss của 1 token bằng cách clip ratio vào
#              [1 - eps_low, 1 + eps_high] rồi lấy -min(ratio*adv, clipped*adv).
# - Đầu vào  : ratio (>= 0 hữu hạn), adv (hữu hạn), eps_low (>= 0 hữu hạn),
#              eps_high (None hoặc >= 0 hữu hạn; None dùng eps_low).
# - Đầu ra   : float; ném ValueError nếu dữ liệu ngoài miền hoặc bool.
# ==============================================================================
def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if not _is_finite_number(ratio) or ratio < 0:
        raise ValueError(f"ratio phải là số hữu hạn >= 0, nhận {ratio!r}.")
    if not _is_finite_number(adv):
        raise ValueError(f"adv phải là số hữu hạn, nhận {adv!r}.")
    if not _is_finite_number(eps_low) or eps_low < 0:
        raise ValueError(f"eps_low phải là số hữu hạn >= 0, nhận {eps_low!r}.")
    if eps_high is None:
        eps_high_val = float(eps_low)
    elif _is_finite_number(eps_high) and eps_high >= 0:
        eps_high_val = float(eps_high)
    else:
        raise ValueError(f"eps_high phải là None hoặc số hữu hạn >= 0, nhận {eps_high!r}.")

    ratio_f = float(ratio)
    adv_f = float(adv)
    clipped = min(max(ratio_f, 1.0 - float(eps_low)), 1.0 + eps_high_val)
    return float(-min(ratio_f * adv_f, clipped * adv_f))


# ==============================================================================
# Khối aggregate_loss:
# - Tác dụng : Gộp loss các token có mask=1 trên toàn batch theo kiểu 'grpo'
#              (trung bình theo từng completion) hoặc 'dapo' (trung bình toàn token).
# - Đầu vào  : per_token (list[list[float]]), mask (list[list[int]] chỉ 0/1 cùng kích thước),
#              loss_type ('grpo' | 'dapo').
# - Đầu ra   : float; ném ValueError nếu sai hình dạng, kiểu hoặc loss_type.
# ==============================================================================
def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if loss_type not in {"grpo", "dapo"}:
        raise ValueError(f"loss_type phải là 'grpo' hoặc 'dapo', nhận {loss_type!r}.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list có cùng số hàng.")

    kept_rows: list[list[float]] = []
    for row_loss, row_mask in zip(per_token, mask):
        if not isinstance(row_loss, list) or not isinstance(row_mask, list) or len(row_loss) != len(row_mask):
            raise ValueError("Từng hàng của per_token và mask phải là list cùng độ dài.")
        kept: list[float] = []
        for loss_val, mask_val in zip(row_loss, row_mask):
            if not _is_finite_number(loss_val):
                raise ValueError(f"Giá trị token loss không hợp lệ: {loss_val!r}.")
            if isinstance(mask_val, bool) or not isinstance(mask_val, int) or mask_val not in (0, 1):
                raise ValueError(f"Giá trị mask phải là int 0 hoặc 1, nhận {mask_val!r}.")
            if mask_val == 1:
                kept.append(float(loss_val))
        kept_rows.append(kept)

    if not kept_rows:
        return 0.0
    if loss_type == "grpo":
        row_means = [sum(kept) / len(kept) if kept else 0.0 for kept in kept_rows]
        return sum(row_means) / len(row_means)
    total_tokens = sum(len(kept) for kept in kept_rows)
    if total_tokens == 0:
        return 0.0
    return sum(sum(kept) for kept in kept_rows) / total_tokens
