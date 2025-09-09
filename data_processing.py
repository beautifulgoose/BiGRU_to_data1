import numpy as np
from scipy.signal import savgol_filter, stft
from typing import Optional, Literal
from config import ACCEL_GYRO_RATE, WINDOW_SECONDS, OVERLAP_RATIO
import warnings

#==============对齐函数=================
def align_sensors(accel_df=None, gyro_df=None):
    """返回分离的IMU和PPG对齐数据"""
    # 初始化返回结构
    aligned_imu = {}

    if accel_df is not None:
        accel_df.columns = ["timestamp", "x", "y", "z"]
    if gyro_df is not None:
        gyro_df.columns = ["timestamp", "x", "y", "z"]

    n = min(len(accel_df), len(gyro_df))

    if accel_df is not None:
        aligned_imu['accel'] = accel_df[:n][['x', 'y', 'z']].values

    if gyro_df is not None:
        aligned_imu['gyro'] = gyro_df[:n][['x', 'y', 'z']].values

    return aligned_imu

#z分数归一化
def zscore_normalize(x, axis=0, robust=False, eps=1e-12):
    """
    对信号进行 Z 分数归一化。
    - x: np.ndarray，1D 或 2D（形如 [样本数, 通道数] 或 [通道数, 样本数]）
    - axis: 计算均值/标准差的轴。若 x.shape = (N, C)，通常 axis=0 表示按每列（通道）归一化
    - robust: 若为 True，使用中位数/MAD 的稳健标准化（适合含异常值的数据）
    - eps: 防止除零
    返回：与 x 同形状的归一化结果
    """
    x = np.asarray(x, dtype=float)

    # 对 NaN 进行掩码处理（仅在统计时忽略 NaN）
    if robust:
        # 中位数与 MAD（1.4826 * MAD ~ std for Gaussian）
        median = np.nanmedian(x, axis=axis, keepdims=True)
        mad = np.nanmedian(np.abs(x - median), axis=axis, keepdims=True)
        scale = 1.4826 * mad
        scale = np.where(scale < eps, 1.0, scale)
        z = (x - median) / scale
    else:
        mean = np.nanmean(x, axis=axis, keepdims=True)
        std = np.nanstd(x, axis=axis, keepdims=True)
        std = np.where(std < eps, 1.0, std)
        z = (x - mean) / std

    return z

# ---------- 滤波 ----------
# 基础工具
def _axis_len(x: np.ndarray, axis: int) -> int:
    axis = axis if axis >= 0 else x.ndim + axis
    return x.shape[axis]

def _make_odd_leq(n: int, limit: int) -> int:
    """返回 ≤ limit 的最大奇数（至少为 1）。"""
    n = min(int(n), int(limit))
    if n % 2 == 0:
        n -= 1
    return max(n, 1)

#缺省值添加
def _nan_fill_linear(arr: np.ndarray, axis: int = 0) -> np.ndarray:
    """
    沿 axis 对 NaN 线性插值（两端用最近非 NaN 外推）。
    对不含 NaN 的数组零开销返回。
    """
    arr = np.asarray(arr, dtype=float)
    if not np.isnan(arr).any():
        return arr

    arr_swapped = np.swapaxes(arr, axis, -1)     # -> [..., L]
    *lead, L = arr_swapped.shape
    flat = arr_swapped.reshape(-1, L)
    idx = np.arange(L)

    for i in range(flat.shape[0]):
        y = flat[i]
        mask = np.isnan(y)
        if mask.all():
            continue
        # 两端外推
        if mask[0]:
            first = np.argmax(~mask)
            y[:first] = y[first]
        if mask[-1]:
            last = L - 1 - np.argmax((~mask)[::-1])
            y[last + 1:] = y[last]
        # 线性插值
        mask = np.isnan(y)
        if mask.any():
            y[mask] = np.interp(idx[mask], idx[~mask], y[~mask])
        flat[i] = y

    out = flat.reshape(*lead, L)
    return np.swapaxes(out, -1, axis)

#滤波函数
def savgol_smooth(
    x: np.ndarray,
    window_length: int = 9,
    polyorder: int = 3,
    axis: int = 0,
    mode: str = "interp",
) -> np.ndarray:
    """
    仅做 Savitzky–Golay 平滑（不含归一化），适用于 IMU 多通道信号。
    - 自动填补 NaN
    - 确保 window_length 为奇数、且 > polyorder、且 ≤ 序列长度
    - 序列太短时自动降阶；仍不满足则跳过平滑（返回插值后的数据）

    参数
    ----
    x : np.ndarray
        1D/2D/ND 数组；沿 axis 平滑。常见为 (T, C) 且 axis=0。
    window_length : int
        窗口长度（需奇数）。建议与采样率和预期平滑强度匹配，如 7/9/11。
    polyorder : int
        多项式阶（2~3 常用；高阶谨慎）。
    axis : int
        平滑维度（时间维）。
    mode : str
        边界模式，默认 'interp'，也可用 'nearest'/'mirror' 等。

    返回
    ----
    y : np.ndarray
        与 x 同形状的平滑结果。
    """
    x = np.asarray(x, dtype=float)
    L = _axis_len(x, axis)
    if L == 0:
        return x.copy()

    # NaN 修补
    x_filled = _nan_fill_linear(x, axis=axis)

    # 约束阶数与窗口
    poly = int(max(1, min(polyorder, max(L - 1, 1))))
    wl = _make_odd_leq(window_length, L)

    if wl <= poly:
        wl = poly + 2 if (poly + 2) % 2 == 1 else poly + 3
        if wl > L:
            # 再尝试降阶
            poly = min(poly, max(L - 2, 1))
            wl = poly + 2 if (poly + 2) % 2 == 1 else poly + 3
            if wl > L:
                warnings.warn(
                    f"[S-G] 序列过短(L={L})无法满足 (window={window_length}, poly={polyorder})，跳过平滑。"
                )
                return x_filled

    # 双保险：'interp' 需要 wl ≤ L（此处应已满足）
    if mode == "interp" and wl > L:
        wl = _make_odd_leq(wl, L)

    return savgol_filter(x_filled, window_length=wl, polyorder=poly, axis=axis, mode=mode)

#傅里叶变换
# 计算单个帧数
def stft_frame_count(N, fs=ACCEL_GYRO_RATE, window_size=WINDOW_SECONDS, step_size=OVERLAP_RATIO, nfft=128, boundary=None):
    """
    给定信号长度 N，返回 STFT 帧数 T
    """
    x = np.zeros(N)
    noverlap = window_size - step_size
    f, t, Zxx = stft(
        x,
        fs=fs,
        nperseg=window_size,
        noverlap=noverlap,
        nfft=nfft,
        boundary=boundary,
    )
    return Zxx.shape[1]

#计算统一T_fix
def compute_T_fix(merged_list, fs=ACCEL_GYRO_RATE, window_size=WINDOW_SECONDS, step_size=OVERLAP_RATIO, nfft=128, boundary=None, percentile=95):
    """
    根据 merged_list 中每个样本的长度，计算统一帧数 T_fix
    """
    lengths = [x.shape[0] for x in merged_list]   # 每个样本的采样点数 Ti
    T_list = [stft_frame_count(N, fs, window_size, step_size, nfft, boundary) for N in lengths]

    T_arr = np.array(T_list)
    stats = {
        "min": int(T_arr.min()),
        "max": int(T_arr.max()),
        "mean": float(T_arr.mean()),
        "p50": int(np.percentile(T_arr, 50)),
        "p90": int(np.percentile(T_arr, 90)),
        "p95": int(np.percentile(T_arr, 95)),
        "p99": int(np.percentile(T_arr, 99)),
    }
    T_fix = int(np.percentile(T_arr, percentile))  # 默认取 95 分位
    return T_fix

# 固定大小的傅里叶变换函数
def _pad_or_crop_time(S: np.ndarray, T_fix: int,
                      mode_crop: Literal["center","left","right"]="center",
                      pad_value: float=0.0) -> np.ndarray:
    """
    S: (T_frames, F_bins)
    统一时间帧数到 T_fix
    """
    T, F = S.shape
    if T == T_fix:
        return S
    if T > T_fix:
        if mode_crop == "center":
            start = (T - T_fix)//2
        elif mode_crop == "left":
            start = 0
        elif mode_crop == "right":
            start = T - T_fix
        else:
            raise ValueError("mode_crop must be 'center'|'left'|'right'")
        return S[start:start+T_fix, :]
    # T < T_fix：右侧补零（也可按需改成左右对称补）
    out = np.full((T_fix, F), pad_value, dtype=S.dtype)
    out[:T, :] = S
    return out

def imu_to_spectrogram_fixed(
    imu_data: np.ndarray,                 # (T, 6)
    T_fix: int,                           # 统一后的时间帧数
    fs: int = ACCEL_GYRO_RATE,
    window_size: int = WINDOW_SECONDS,
    step_size: int = OVERLAP_RATIO,
    nfft: int = 128,
    fmax: float = 17.0,
    keep_dc: bool = False,                # 是否保留0Hz（直流分量）
    boundary: Optional[str] = None,       # 与你统计T_fix时的设置保持一致：None/‘zeros’
    scale: Literal["mag","power","logmag","logpower"] = "mag",
    crop_mode: Literal["center","left","right"] = "center",
    pad_value: float = 0.0,
):
    """
    返回 spec: (6, T_fix, F) 和 (f_used,) 频率轴（用于检查/可视化）
    - 固定频率维由 fs/nfft/fmax/keep_dc 决定；固定时间维由 T_fix 决定
    - boundary 建议与计算 T_fix 的方法一致（都用 None 或都用 'zeros'）
    - scale 可选幅度/功率/对数尺度
    """
    assert imu_data.ndim == 2 and imu_data.shape[1] == 6, "imu_data 形状需为 (T, 6)"
    n_channels = imu_data.shape[1]
    noverlap = window_size - step_size

    spectrograms = []
    f_used_mask = None
    f_used_vals = None

    # 逐通道 STFT
    for c in range(n_channels):
        f, t, Zxx = stft(
            imu_data[:, c],
            fs=fs,
            nperseg=window_size,
            noverlap=noverlap,
            nfft=nfft,
            boundary=boundary
        )
        # 幅度/功率及对数尺度
        if scale == "mag":
            S = np.abs(Zxx).T                                    # (T_frames, F_bins)
        elif scale == "power":
            S = (np.abs(Zxx) ** 2).T
        elif scale == "logmag":
            S = np.log1p(np.abs(Zxx)).T                          # log(1+|Z|)
        elif scale == "logpower":
            S = np.log1p((np.abs(Zxx) ** 2)).T
        else:
            raise ValueError("scale must be 'mag'|'power'|'logmag'|'logpower'")

        # 频率选择（是否包含0Hz）
        if f_used_mask is None:
            if keep_dc:
                f_used_mask = (f <= fmax)
            else:
                f_used_mask = (f > 0) & (f <= fmax)
            f_used_vals = f[f_used_mask]
        S = S[:, f_used_mask]                                    # (T_frames, F_sel)

        # 时间维统一到 T_fix
        S = _pad_or_crop_time(S, T_fix=T_fix, mode_crop=crop_mode, pad_value=pad_value)
        spectrograms.append(S)

    spec = np.stack(spectrograms, axis=0)                        # (6, T_fix, F_sel)
    return spec, f_used_vals