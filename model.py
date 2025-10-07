import math

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# =========================
# 模块 1：共享特征提取
# =========================
class TimeBatchNorm1d(nn.Module):
    """在 (B, T, C) 的特征维度上做 BatchNorm1d"""
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.bn = nn.BatchNorm1d(num_features, eps=eps, momentum=momentum)

    def forward(self, x):
        # 输入 x: (批次B, 时间步T, 特征维C)
        B, T, C = x.shape
        # 转换为 (B, C, T) 以便 BN1d 按通道归一化
        x = x.permute(0, 2, 1)
        x = self.bn(x)
        # 再转换回原来的 (B, T, C)
        x = x.permute(0, 2, 1)
        return x


class BiGRULayerBN(nn.Module):
    """单层 BiGRU + BatchNorm"""
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        # 单层双向 GRU
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        # 双向输出维度为 2*hidden_size
        self.bn = TimeBatchNorm1d(num_features=2 * hidden_size)

    def forward(self, x):
        # 输入 x: (B, T, C_in)
        y, _ = self.gru(x)    # (B, T, 2*hidden_size)
        y = self.bn(y)        # 在通道维度做 BN
        return y


class SharedBiGRUWithBN(nn.Module):
    """两层 BiGRU，每层 hidden=100，每层后接 BatchNorm"""
    def __init__(self, input_dim: int):
        super().__init__()
        # 第一层 BiGRU，输入是原始特征维度
        self.l1 = BiGRULayerBN(input_size=input_dim, hidden_size=100)
        # 第二层 BiGRU，输入是前一层输出的 200 维 (双向)
        self.l2 = BiGRULayerBN(input_size=200, hidden_size=100)

    def forward(self, x):
        # x: (B, T, F)
        x = self.l1(x)   # 输出 (B, T, 200)
        x = self.l2(x)   # 输出 (B, T, 200)
        return x


# =========================
# 模块 2：注意力机制（SE 等）
# =========================
class AttentionBlock(nn.Module):
    """
    SE 注意力模块（替换占位实现，适配共享特征后的张量形状）
    适用输入：x ∈ R^{B×T×C}，其中
      B 为批次，T 为时间步（序列长度），C 为通道数（共享特征维度，例：200）

    三个步骤：
      1) 挤压 F_sq：对时间维做全局平均池化，得到每个通道的全局描述 s ∈ R^{B×C}
         —— 可视作 3D 全局平均池化在本问题中的退化形式（D×H×W 合并为 T）。
      2) 激励 F_ex：两层全连接（FC + ReLU -> FC + Sigmoid），生成通道权重 w ∈ R^{B×C}
         —— 实现公式：F_ex(Z) = σ( W2 · δ(W1 · Z) )
      3) 缩放 F_scale：按通道对原特征逐点相乘，y = x ⊙ w，输出形状与输入相同

    参数：
      channels: 通道数 C（即共享特征输出维度）
      reduction: 压缩比 r，中间层维度为 max(1, C // r)
    """
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=True),  # 对应 X1，后接 ReLU(δ)
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=True),  # 对应 X2，后接 Sigmoid(σ)
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        # ----- 挤压 F_sq：在时间维 T 上做全局平均池化 -----
        s = x.mean(dim=1)            # (B, C)

        # ----- 激励 F_ex：两层全连接得到通道权重 -----
        w = self.fc(s)               # (B, C)

        # ----- 缩放 F_scale：按通道加权输入特征 -----
        w = w.unsqueeze(1)           # (B, 1, C)，以便在时间维上广播
        y = x * w                    # (B, T, C)

        return y


# =========================
# 模块 3：特定任务并行分类
# 说明：
#   - 输入来自“共享特征提取 + 注意力机制”的输出，形状为 (B, T, C)
#   - 并行送入两个完全相同的分支网络：
#       每个分支 = 2 层 BiGRU（每层 hidden=100） + 时间平均池化 + 线性分类
#   - 本模块只负责分支结构与并行调用，损失计算放在多任务学习模块中
# =========================
class _TwoLayerBiGRU(nn.Module):
    """两层 BiGRU 堆叠（每层 hidden=100），输出维度为 2*100=200"""
    def __init__(self, input_dim: int):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,     # 输入特征维 C
            hidden_size=100,          # 每层隐藏单元数
            num_layers=2,             # 两层 BiGRU
            batch_first=True,         # 输入输出均为 (B, T, C)
            bidirectional=True,       # 双向
            dropout=0.0               # 未指定则不使用 dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> y: (B, T, 200)
        y, _ = self.gru(x)
        return y


class _TaskBranch(nn.Module):
    """单个任务分支：2×BiGRU(100) + 时间平均池化 + 线性分类"""
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        self.encoder = _TwoLayerBiGRU(input_dim=input_dim)  # 输出通道固定为 200
        self.classifier = nn.Linear(200, num_classes)       # 线性分类头

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 编码：得到时间维上的序列特征 (B, T, 200)
        h = self.encoder(x)
        # 池化：对时间维做平均，得到全局表征 (B, 200)
        h = h.mean(dim=1)
        # 分类：输出 logits (B, num_classes)
        logits = self.classifier(h)
        return logits


class SpecificTaskParallelClassifier(nn.Module):
    """
    并行分支封装：
      - 分支 A：识别任务（手势分类）
      - 分支 B：鉴别任务（身份分类）
    参数：
      input_dim:  输入特征维 C（来自上游的共享+注意力模块输出）
      num_gestures: 手势类别数
      num_users:    身份类别数
    """
    def __init__(self, input_dim: int, num_gestures: int, num_users: int):
        super().__init__()
        self.branch_rec = _TaskBranch(input_dim=input_dim, num_classes=num_gestures)
        self.branch_id  = _TaskBranch(input_dim=input_dim, num_classes=num_users)

    def forward(self, x: torch.Tensor):
        """
        x: (B, T, C)  —— 并行送入两个分支
        返回：
          logits_rec: (B, num_gestures)  手势识别输出
          logits_id : (B, num_users)     身份鉴别输出
        """
        logits_rec = self.branch_rec(x)
        logits_id  = self.branch_id(x)
        return logits_rec, logits_id


# =========================
# 模块 4：任务头（线性分类器）
# =========================
class UncertaintyWeightedMTLoss(nn.Module):
    """
    多任务联合损失（同方差不确定性加权）
    公式：
        L_total = (1 / (2 * ρ1^2)) * L1 + (1 / (2 * ρ2^2)) * L2 + log(ρ1) + log(ρ2)
    说明：
      - L1：识别任务（如手势分类）的损失
      - L2：鉴别任务（如身份分类）的损失
      - ρ1、ρ2：两个任务的同方差不确定性（可学习标量，始终为正）
      - 为了数值稳定，这里直接优化 log(ρ)（无约束参数），
        计算时用 ρ = exp(logρ)，并代入上式

    使用方式：
      loss_fn = UncertaintyWeightedMTLoss()
      total_loss, info = loss_fn(logits_rec, y_rec, logits_id, y_id)
    """
    def __init__(self, label_smoothing: float = 0.0, init_log_rho1: float = 0.0, init_log_rho2: float = 0.0):
        super().__init__()
        # 两个任务的交叉熵损失（可根据需要更换为 Focal Loss 等）
        self.ce_rec = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.ce_id  = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

        # 可学习参数：log(ρ1)、log(ρ2)，初始化为 0 => ρ=1
        self.log_rho1 = nn.Parameter(torch.tensor(float(init_log_rho1)))
        self.log_rho2 = nn.Parameter(torch.tensor(float(init_log_rho2)))

    def forward(self, logits_rec: torch.Tensor, y_rec: torch.Tensor,
                      logits_id:  torch.Tensor, y_id:  torch.Tensor):
        # 计算两个基础任务损失
        L1 = self.ce_rec(logits_rec, y_rec)  # 识别任务损失
        L2 = self.ce_id (logits_id,  y_id)   # 鉴别任务损失

        # 由 logρ 还原 ρ，并代入联合损失公式
        rho1 = torch.exp(self.log_rho1)      # 保证 ρ1 > 0
        rho2 = torch.exp(self.log_rho2)      # 保证 ρ2 > 0

        total = 0.5 * (L1 / (rho1 ** 2)) + 0.5 * (L2 / (rho2 ** 2)) + torch.log(rho1) + torch.log(rho2)

        # 返回总损失与监控信息（便于日志打印）
        info = {
            "L1_rec": L1.detach(),
            "L2_id":  L2.detach(),
            "rho1":   rho1.detach(),
            "rho2":   rho2.detach(),
            "log_rho1": self.log_rho1.detach(),
            "log_rho2": self.log_rho2.detach(),
        }
        return total, info


# =========================
# 联合模型：把四个模块串联起来（最终前向）
# 说明：
#   - 使用你已实现的模块：
#       SharedBiGRUWithBN（共享特征提取，输出通道固定 200）
#       AttentionBlock    （SE 注意力，按通道加权）
#       SpecificTaskParallelClassifier（并行 2×BiGRU 分支 + 线性分类）
#       UncertaintyWeightedMTLoss（训练时单独实例化，不在本类内部）
#   - 输入形状：x ∈ R^{B×T×F}
#   - 输出：两个任务的 logits
# =========================
class ParallelAttentiveMTModel(nn.Module):
    def __init__(self,
                 input_dim: int,          # 频域特征维 F
                 num_gestures: int,       # 手势类别数
                 num_users: int,          # 身份类别数
                 se_reduction: int = 8):  # SE 模块压缩比
        super().__init__()

        # 1) 共享特征提取：两层 BiGRU(100) + 每层 BN，输出通道固定为 200
        self.shared = SharedBiGRUWithBN(input_dim=input_dim)
        shared_dim = 200

        # 2) 注意力机制：SE 按通道加权（注意参数名为 channels）
        self.attn = AttentionBlock(channels=shared_dim, reduction=se_reduction)

        # 3) 特定任务并行分类：两个相同分支（2×BiGRU(100) + 平均池化 + 线性）
        self.parallel_cls = SpecificTaskParallelClassifier(
            input_dim=shared_dim,
            num_gestures=num_gestures,
            num_users=num_users
        )

    def forward(self, x: torch.Tensor):
        # x: (B, T, F)
        h = self.shared(x)                  # (B, T, 200)
        h = self.attn(h)                    # (B, T, 200)
        logits_rec, logits_id = self.parallel_cls(h)  # (B, G), (B, U)
        return logits_rec, logits_id


# =========================
# 多任务损失（框架）
# 说明：后续可替换为不确定性加权、GradNorm 等动态加权策略
# =========================
class MultiTaskLoss(nn.Module):
    """联合交叉熵损失：L = α * L_rec + β * L_id"""
    def __init__(self, alpha: float = 1.0, beta: float = 1.0, label_smoothing: float = 0.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.ce_rec = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.ce_id  = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, logits_rec, y_rec, logits_id, y_id):
        loss_rec = self.ce_rec(logits_rec, y_rec)
        loss_id  = self.ce_id (logits_id,  y_id)
        total = self.alpha * loss_rec + self.beta * loss_id
        return total, {"rec": loss_rec.detach(), "id": loss_id.detach()}

# ========================================================================
# ==============================
# 1) 将单个 fold 的 dict 适配为 PyTorch Dataset
# ==============================
class IMUKFoldDataset(Dataset):
    """
    将 build_kfold_datasets 返回结构中的一个 split（train/val）包装成 Dataset
    期望 split_dict 形如：
        {
          "X_imu": np.ndarray,    # 形状 (N, T, F) 或 (N, F, T) —— 本类会自动转成 (N, T, F)
          "y": np.ndarray/list,   # 手势标签（可以是字符串或整型）
          # 可选：
          # "y_user": np.ndarray/list  # 身份标签（若没有，则在训练时只优化手势任务）
          # "valid_lengths": np.ndarray # 可选，每条序列的有效长度
        }
    """
    def __init__(self, split_dict: dict, label_map_gesture: dict[str, int], label_map_user: dict[str, int] = None):
        super().__init__()
        X_list = split_dict["X_imu"]  # list[tuple]
        self.meta = []  # 保存 tuple 的第二个元素（关键信息），不用于训练

        feats = []
        for i, xi in enumerate(X_list):
            # ---------- 1) 取出数据矩阵与附加信息 ----------
            if isinstance(xi, (list, tuple)):
                data = xi[0]  # 第一个元素：真正的数据
                self.meta.append(xi[1] if len(xi) > 1 else None)
            else:
                data = xi
                self.meta.append(None)

            a = np.asarray(data, dtype=np.float32)

            # ---------- 2) 形状统一为 (T, F) ----------
            if a.ndim == 3:
                # 认为是 (C, T, F0)；把通道并到特征维 -> (T, C*F0)
                C, T, F0 = a.shape
                a = a.transpose(1, 0, 2).reshape(T, C * F0)
            elif a.ndim == 2:
                # (T, F) 或 (F, T)；若首维更小，认为是 (F, T)，转置为 (T, F)
                if a.shape[0] < a.shape[1]:
                    a = a.T
            else:
                raise ValueError(f"样本 {i} 不是二维/三维矩阵，拿到形状 {a.shape}")

            feats.append(a)

        # ---------- 3) 堆叠为 (N, T, F) ----------
        T, F = feats[0].shape
        if not all(arr.shape == (T, F) for arr in feats):
            raise ValueError("样本尺寸不一致，请先把所有样本统一到相同的 (T, F) 形状。"
                             f"前几个样本的形状: {[arr.shape for arr in feats[:5]]}")
        X = np.stack(feats, axis=0)  # (N, T, F)
        self.X = torch.from_numpy(X).float()

        # 手势标签：字符串 -> 索引
        y_g = split_dict["y"]
        self.y_g = torch.tensor([label_map_gesture[str(v)] for v in y_g], dtype=torch.long)

        # 身份标签（可选）
        #self.has_user = "y_user" in split_dict and split_dict["y_user"] is not None
        #if self.has_user:
        #    y_u = split_dict["y_user"]
        #    if label_map_user is None:
        #        # 若未提供用户映射，则现场生成
        #         uniq = sorted({str(v) for v in y_u})
        #        label_map_user = {k: i for i, k in enumerate(uniq)}
        #    self.y_u = torch.tensor([label_map_user[str(v)] for v in y_u], dtype=torch.long)
        #else:
        #    # 没有身份标签时，给一个占位 0 张量，后续设置 β=0 即可只训练手势任务
        #    self.y_u = torch.zeros(len(self.X), dtype=torch.long)

        # 可选的有效长度
        self.valid_lengths = split_dict.get("valid_lengths", None)

    def __len__(self):
        return self.X.size(0)

    def __getitem__(self, idx):
        #item = (self.X[idx], self.y_g[idx], self.y_u[idx])
        item = (self.X[idx], self.y_g[idx])
        # 如需把 valid_lengths 一并返回，可在这里附带
        return item

# ==============================
# 2) 标签映射工具：字符串 -> 索引
# ==============================
def build_label_map(values: list) -> dict[str, int]:
    """将标签（可能是字符串）映射为连续整数索引"""
    uniq = sorted({str(v) for v in values})
    return {k: i for i, k in enumerate(uniq)}

def _compute_macro_recall_f1_spe(y_true: torch.Tensor, y_pred: torch.Tensor, num_classes: int):
    """
    基于混淆矩阵计算 macro recall、macro F1、macro specificity（多分类）
    y_true, y_pred: (N,) LongTensor
    """
    with torch.no_grad():
        cm = torch.zeros((num_classes, num_classes), dtype=torch.long)
        for t, p in zip(y_true, y_pred):
            cm[t, p] += 1

        tp = cm.diag()
        support = cm.sum(dim=1)     # TP + FN
        pred_pos = cm.sum(dim=0)    # TP + FP
        total = cm.sum()

        eps = 1e-12
        fn = support - tp
        fp = pred_pos - tp
        tn = total - tp - fp - fn

        recall_per_class = tp.float() / (support.float() + eps)
        precision_per_class = tp.float() / (pred_pos.float() + eps)
        specificity_per_class = tn.float() / (tn.float() + fp.float() + eps)
        f1_per_class = 2 * precision_per_class * recall_per_class / (precision_per_class + recall_per_class + eps)

        macro_recall = recall_per_class.mean().item()
        macro_f1 = f1_per_class.mean().item()
        macro_spe = specificity_per_class.mean().item()
        return macro_recall, macro_f1, macro_spe

# ==============================
# 3) K 折训练主流程（带早停）
# ==============================
def train_kfold(
    datasets: list[dict[str, dict]],
    num_epochs: int = 100,          # 默认训练 100 轮（早停会提前结束）
    batch_size: int = 64,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    early_stopping: bool = True,    # 开启早停
    patience: int = 10,             # 容忍多少轮没有提升
    min_delta: float = 1e-4,        # 最小提升幅度
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold_results = []

    for fold_id, fold in enumerate(datasets, 1):
        print(f"\n========== Fold {fold_id} / {len(datasets)} ==========")
        train_split = fold["train"]
        val_split   = fold["val"]

        # —— 手势标签映射（基于训练集构建）——
        label_map_g = build_label_map(train_split["y"])
        num_gestures = len(label_map_g)

        # —— DataLoader ——
        train_ds = IMUKFoldDataset(train_split, label_map_g)
        val_ds   = IMUKFoldDataset(val_split,   label_map_g)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
        val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, drop_last=False)

        # —— 模型 ——（输入维度 F 从数据推断）
        _, T, F = train_ds.X.shape
        model = ParallelAttentiveMTModel(
            input_dim=F,
            num_gestures=num_gestures,
            num_users=1  # 这里只训练手势
        ).to(device)

        criterion = MultiTaskLoss(alpha=1, beta=0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        # —— 早停相关变量 ——
        best_acc = 0.0
        best_val_loss = float("inf")
        best_recall = 0.0
        best_f1 = 0.0
        best_state = None
        epochs_no_improve = 0

        for epoch in range(1, num_epochs + 1):
            # —— 训练 ——
            model.train()
            total_loss, n = 0.0, 0
            for x, y_g in train_loader:
                x, y_g= x.to(device), y_g.to(device)
                optimizer.zero_grad()
                logits_g, _ = model(x)
                loss, _ = criterion(logits_g, y_g, logits_g, y_g)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                total_loss += loss.item() * x.size(0)
                n += x.size(0)
            train_loss = total_loss / max(1, n)

            # —— 验证 ——
            model.eval()
            val_loss, correct_g, tot = 0.0, 0, 0
            all_true, all_pred = [], []  # 新增：收集标签与预测
            with torch.no_grad():
                for x, y_g in val_loader:
                    x, y_g = x.to(device), y_g.to(device)
                    lg, _ = model(x)
                    loss, _ = criterion(lg, y_g, lg, y_g)
                    val_loss += loss.item() * x.size(0)
                    pred_g = lg.argmax(1)
                    correct_g += (pred_g == y_g).sum().item()
                    tot += x.size(0)

                    # 收集到 CPU 上，便于后续构建混淆矩阵
                    all_true.append(y_g.detach().cpu())
                    all_pred.append(pred_g.detach().cpu())

            val_loss /= max(1, tot)
            acc_g = correct_g / max(1, tot)
            # 计算 macro recall & macro F1
            all_true = torch.cat(all_true, dim=0)
            all_pred = torch.cat(all_pred, dim=0)
            macro_recall, macro_f1, macro_spe = _compute_macro_recall_f1_spe(all_true, all_pred, num_classes=num_gestures)

            print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} "
                  f"| val_loss={val_loss:.4f} | gesture_acc={acc_g:.3f}"
                  f"| macro_recall={macro_recall:.3f} | macro_f1={macro_f1:.3f} | macro_spe={macro_spe:.3f}")

            if acc_g > best_acc + min_delta:
                best_acc = acc_g
                best_val_loss = val_loss
                best_recall = macro_recall
                best_f1 = macro_f1
                best_spe = macro_spe
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            # —— 提前停止 ——
            if early_stopping and epochs_no_improve >= patience:
                print(f"早停触发！在第 {epoch} 轮停止，最佳 acc={best_acc:.3f}")
                break

        # —— 恢复并保存最佳模型 ——
        if best_state is not None:
            model.load_state_dict(best_state)
            torch.save(model.state_dict(), f"best_model_fold{fold_id}.pt")
            print(f"Fold {fold_id} 最优模型已保存 (val_acc={best_acc:.3f})")

        fold_results.append((best_acc, best_val_loss, best_recall, best_f1, best_spe))

    return fold_results


# ==============================
# 4) 训练入口
# ==============================
def run_with_your_kfold(datasets):
    """
    直接把 build_kfold_datasets 的返回传进来即可：
        datasets, selected_categories = build_kfold_datasets(n_splits=5)
        run_with_your_kfold(datasets)
    """
    results = train_kfold(
        datasets=datasets,
        num_epochs=100,     # 设大一点，早停会提前终止
        batch_size=64,
        lr=2e-3,
        weight_decay=1e-4,
        early_stopping=True,
        patience=10,
        min_delta=1e-4
    )
    results = np.array(results)  # shape: (folds, 5)
    accs = results[:, 0]
    losses = results[:, 1]
    recalls = results[:, 2]
    f1s = results[:, 3]
    spes = results[:, 4]

    acc_mean = accs.mean() * 100
    acc_std = accs.std(ddof=1) * 100
    loss_mean = losses.mean()
    loss_std = losses.std(ddof=1)
    rec_mean = recalls.mean() * 100
    rec_std = recalls.std(ddof=1) * 100
    f1_mean = f1s.mean() * 100
    f1_std = f1s.std(ddof=1) * 100
    spe_mean = spes.mean() * 100
    spe_std = spes.std(ddof=1) * 100

    print("\n========== Cross-validation Results ==========")
    print(f"Gesture Accuracy: {acc_mean:.2f} ± {acc_std:.2f} %")
    print(f"Macro Recall:     {rec_mean:.2f} ± {rec_std:.2f} %")
    print(f"Macro F1:         {f1_mean:.2f} ± {f1_std:.2f} %")
    print(f"Macro Specificity:{spe_mean:.2f} ± {spe_std:.2f} %")
    print(f"Validation Loss:  {loss_mean:.4f} ± {loss_std:.4f}")
