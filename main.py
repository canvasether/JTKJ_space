import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

# ==========================================
# 1. 环境配置与数据路径
# ==========================================
# 修改这里指向你的实际文件路径
data_path = "F:/GRU/GRU_prediction/data/Metro/Metro_Interstate_Traffic_Volume.csv"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"当前使用设备: {device}")


# ==========================================
# 2. 数据预处理 (多维特征集成)
# ==========================================
def load_and_preprocess(path):
    # 读取数据
    df = pd.read_csv(path)

    # A. 时间特征处理
    df['date_time'] = pd.to_datetime(df['date_time'])
    df['hour'] = df['date_time'].dt.hour
    df['dayofweek'] = df['date_time'].dt.dayofweek
    df['month'] = df['date_time'].dt.month

    # B. 节假日二值化：None -> 0, 其他 -> 1
    df['holiday'] = df['holiday'].apply(lambda x: 0 if x == 'None' else 1)

    # C. 特征列筛选 (流量放在第一列，方便后续处理)
    # 包含：流量、温度、降雨量、积雪量、云量、节假日、小时、周几、月份
    feature_cols = ['traffic_volume', 'temp', 'rain_1h', 'snow_1h',
                    'clouds_all', 'holiday', 'hour', 'dayofweek', 'month']
    df_selected = df[feature_cols].copy()

    # D. 归一化
    scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()

    # 全量归一化用于模型输入
    data_scaled = scaler.fit_transform(df_selected.values)
    # 目标值独立归一化用于反预测
    target_scaler.fit(df_selected[['traffic_volume']].values)

    # E. 构建滑动窗口 (Lookback=90)
    lookback = 168
    X, y = [], []
    for i in range(lookback, len(data_scaled)):
        X.append(data_scaled[i - lookback:i])
        y.append(data_scaled[i, 0])  # 目标是预测下一小时流量

    X, y = np.array(X), np.array(y)

    # F. 划分训练集和测试集 (90/10)
    test_size = int(0.1 * len(X))
    train_x, test_x = X[:-test_size], X[-test_size:]
    train_y, test_y = y[:-test_size], y[-test_size:]

    return train_x, train_y, test_x, test_y, target_scaler, len(feature_cols)


# ==========================================
# 3. GRU 网络定义
# ==========================================
class TrafficGRUNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, n_layers):
        super(TrafficGRUNet, self).__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.gru = nn.GRU(input_dim, hidden_dim, n_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x, h):
        out, h = self.gru(x, h)
        # 取最后一个时间步的输出
        out = self.fc(self.relu(out[:, -1]))
        return out, h

    def init_hidden(self, batch_size):
        return torch.zeros(self.n_layers, batch_size, self.hidden_dim).to(device)


# ==========================================
# 4. 训练与评估函数
# ==========================================
def train_engine(loader, in_dim):
    model = TrafficGRUNet(in_dim, 256, 1, 2).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print("\n--- 智慧交通：多因素融合 GRU 模型开始训练 ---")
    model.train()
    for epoch in range(20):  # 为节省时间设为5，实际可调为10-20
        start = time.time()
        loss_list = []
        for x, y in loader:
            h = model.init_hidden(x.size(0))
            model.zero_grad()
            out, _ = model(x.to(device).float(), h)
            loss = criterion(out, y.to(device).float().unsqueeze(1))
            loss.backward()
            optimizer.step()
            loss_list.append(loss.item())
        print(f"Epoch {epoch + 1}/20 | 平均 Loss: {np.mean(loss_list):.6f} | 耗时: {time.time() - start:.2f}s")
    return model


def evaluate_engine(model, test_x, test_y, target_scaler):
    model.eval()
    inputs = torch.from_numpy(test_x).to(device).float()
    with torch.no_grad():
        h = model.init_hidden(inputs.shape[0])
        out, _ = model(inputs, h)

        # 反归一化处理
        pred_np = out.cpu().numpy().reshape(-1, 1)
        real_np = test_y.reshape(-1, 1)

        pred_rescaled = target_scaler.inverse_transform(pred_np).flatten()
        real_rescaled = target_scaler.inverse_transform(real_np).flatten()

        # 计算 sMAPE 误差
        smape = np.mean(np.abs(pred_rescaled - real_rescaled) /
                        ((np.abs(real_rescaled) + np.abs(pred_rescaled)) / 2)) * 100
        return pred_rescaled, real_rescaled, smape


# ==========================================
# 5. 主程序执行与结果展示
# ==========================================
if __name__ == "__main__":
    # 1. 数据准备
    try:
        tx, ty, tex, tey, t_scaler, input_dim = load_and_preprocess(data_path)
    except FileNotFoundError:
        print("错误：未找到数据文件，请检查 ./data/traffic_weather.csv 是否存在。")
        exit()

    # 2. 包装数据加载器
    train_loader = DataLoader(TensorDataset(torch.from_numpy(tx), torch.from_numpy(ty)),
                              batch_size=512, shuffle=True, drop_last=True)

    # 3. 训练模型
    final_model = train_engine(train_loader, input_dim)

    # 4. 执行预测与评估
    p, r, error = evaluate_engine(final_model, tex, tey, t_scaler)
    print(f"\n--- 评估完成 | 系统平均预测误差 (sMAPE): {error:.4f}% ---")

    # ✅ 修正后的模型保存代码（变量名已改为 final_model）
    torch.save(final_model.state_dict(), "traffic_gru_model.pth")
    print("✅ 模型已成功保存为 traffic_gru_model.pth")

    # 5. 竞赛可视化绘图
    plt.figure(figsize=(15, 7))
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 用于显示中文
    plt.rcParams['axes.unicode_minus'] = False  # 用于正常显示负号

    # 选取最后 168 小时（正好一周）的数据进行对比展示
    display_hours = 168
    plt.plot(r[-display_hours:], label="实际观测流量 (含气象干扰项)", color="#1f77b4", linewidth=2.5, alpha=0.8)
    plt.plot(p[-display_hours:], label=f"多维感知 GRU 预测 (sMAPE: {error:.2f}%)",
             color="#ff7f0e", linestyle="--", linewidth=2)

    plt.title("融合气象特征的城市快速路交通流量精准预测曲线", fontsize=16, pad=20)
    plt.xlabel("观测时间步长 (小时)", fontsize=13)
    plt.ylabel("交通流量 (辆/小时)", fontsize=13)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='upper right', fontsize=12)

    # 添加注释说明气象因素的加入
    plt.text(10, np.min(r[-display_hours:]),
             "模型特征输入：\n[流量, 温度, 降水, 积雪, 云量, 节假日, 时间因子]",
             bbox=dict(facecolor='white', alpha=0.5), fontsize=10)

    plt.tight_layout()
    plt.savefig("competition_traffic_result.png", dpi=300)  # 保存高清图
    plt.show()