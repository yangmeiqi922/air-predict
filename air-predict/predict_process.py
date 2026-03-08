import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
# from sklearn.metrics import mean_absolute_error, mean_squared_error  # 注释掉避免报错
import warnings
warnings.filterwarnings('ignore')

print("✅ 所有库导入成功！")

file_path = r'D:\所需软件\ARIMA\air_data.csv'
try:
    df = pd.read_csv(file_path, encoding='utf-8')
except UnicodeDecodeError:
    df = pd.read_csv(file_path, encoding='gbk')  

# 2. 清理列名（解决之前的 KeyError 问题）
df.columns = df.columns.str.strip()

# 3. 处理日期列（时间序列必须）
df['date'] = pd.to_datetime(df['date'])
df.set_index('date', inplace=True)
# 1. 确保 pm25 和 pm10 都是纯数值型（避免计算错误）
df['pm25'] = pd.to_numeric(df['pm25'], errors='coerce')
df['pm10'] = pd.to_numeric(df['pm10'], errors='coerce')

# 2. 计算 AQI = pm25 与 pm10 的最大值（自动忽略空值）
df['AQI'] = df[['pm25', 'pm10']].max(axis=1, skipna=True)

# 3. 去除空值（可选，保证后续分析纯净）
df = df.dropna(subset=['AQI'])

print("✅ AQI 计算完成（取 pm25 与 pm10 最大值）！")
print(f"数据形状: {df.shape}")
print("\n前5行数据（含 AQI）:")
print(df[['pm25', 'pm10', 'AQI']].head())

# 确保绘图前数据已清理（承接之前的AQI计算逻辑）
df['AQI'] = df[['pm25', 'pm10']].max(axis=1)  # 重新确认AQI计算逻辑
df = df.dropna(subset=['AQI'])  # 关键：删除AQI空值，避免绘图报错

# 数据可视化（优化版）
plt.figure(figsize=(12, 6))
# 绘制AQI时间序列曲线
plt.plot(df.index, df['AQI'], linewidth=1, color='#1f77b4', label='历史AQI')
# 美化图表
plt.title('空气质量数据时间序列', fontsize=14, pad=10)
plt.xlabel('日期', fontsize=12)
plt.ylabel('AQI指数', fontsize=12)
plt.grid(True, alpha=0.3)
plt.legend(loc='upper right')
plt.tight_layout()  # 适配日期标签显示
plt.show()

print("✅ 数据可视化完成！")

from statsmodels.tsa.stattools import adfuller

def check_stationarity(timeseries):
    """检查时间序列的平稳性"""
    result = adfuller(timeseries.dropna())
    print('ADF统计量: %f' % result[0])
    print('p-value: %f' % result[1])
    print('临界值:')
    for key, value in result[4].items():
        print('\t%s: %.3f' % (key, value))
    
    if result[1] <= 0.05:
        print("✅ 数据是平稳的 (p-value <= 0.05)")
        return True
    else:
        print("❌ 数据是非平稳的 (p-value > 0.05)")
        return False

print("原始数据的平稳性检验:")
is_stationary = check_stationarity(df['AQI'])


# 你已经判断数据是平稳的，直接用原始 AQI
data_for_analysis = df['AQI'].dropna()

# 绘制 ACF 和 PACF 图
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
plot_acf(data_for_analysis, ax=ax1, lags=20)
plot_pacf(data_for_analysis, ax=ax2, lags=20)
plt.tight_layout()
plt.show()

print("✅ ACF 和 PACF 图绘制完成！")
print("根据图形观察：")
print("- ACF 图截尾位置 → 提示 q 值")
print("- PACF 图截尾位置 → 提示 p 值")

# 基于ACF/PACF图的观察，我们初步选择参数
if not is_stationary:
    d = 1  # 一阶差分
else:
    d = 0  # 无需差分

# 根据ACF/PACF的截尾特性，初步选择p=2, q=1
p = 2
q = 1

# 打印最终确定的参数（含平稳性状态说明）
print(f"📊 基于数据平稳性与ACF/PACF图的参数配置")
print(f"数据平稳性: {'平稳' if is_stationary else '非平稳'}")
print(f"初步确定的ARIMA参数: p={p}, d={d}, q={q}")
print(f"模型标识: ARIMA({p},{d},{q})")


# 1. 数据最终清洗（确保建模无异常）
df['AQI'] = pd.to_numeric(df['AQI'], errors='coerce').dropna()

# 2. 时间序列专用划分：严格按时间顺序切分，绝不打乱
train_split_idx = int(len(df) * 0.8)
# 训练集：前80%时间数据 | 测试集：后20%时间数据
train_data = df['AQI'][:train_split_idx]
test_data = df['AQI'][train_split_idx:]

# 3. 打印划分结果
print(f"训练集时间范围: {df.index[0]} 至 {df.index[train_split_idx-1]}")
print(f"测试集时间范围: {df.index[train_split_idx]} 至 {df.index[-1]}")
print(f"训练集大小: {len(train_data)}")
print(f"测试集大小: {len(test_data)}")

print("开始训练ARIMA模型...")

# 1. 创建并训练ARIMA模型（使用你选定的 p, d, q）
model = ARIMA(train_data, order=(p, d, q))
fitted_model = model.fit()
print("✅ 模型训练完成！")
print(fitted_model.summary())

# 2. 绘制残差诊断图（模型是否合格的关键）
residuals = fitted_model.resid
plt.figure(figsize=(12, 8))

# 残差时间序列
plt.subplot(2, 2, 1)
plt.plot(residuals)
plt.title('残差时间序列')
plt.grid(True, alpha=0.3)

# 残差直方图
plt.subplot(2, 2, 2)
plt.hist(residuals, bins=20)
plt.title('残差分布')
plt.grid(True, alpha=0.3)

# 残差ACF图
plt.subplot(2, 2, 3)
plot_acf(residuals, ax=plt.gca(), lags=20)
plt.title('残差ACF')

# Q-Q图（检验正态性）
plt.subplot(2, 2, 4)
from scipy import stats
stats.probplot(residuals, dist="norm", plot=plt)
plt.title('Q-Q图')

plt.tight_layout()
plt.show()
print("✅ 模型诊断完成！")

# 3. 预测未来7天
forecast_steps = 7
forecast = fitted_model.forecast(steps=forecast_steps)
# 生成预测日期（从最后一条历史数据的下一天开始）
forecast_index = pd.date_range(
    start=df.index[-1] + pd.Timedelta(days=1),
    periods=forecast_steps,
    freq='D'
)

# 4. 封装预测结果
forecast_df = pd.DataFrame({
    'date': forecast_index,
    'forecast': forecast
})
forecast_df.set_index('date', inplace=True)

print("✅ 预测完成！")
print("=== 未来7天的AQI预测值 ===")
print(forecast_df.round(2))

# 5. 可视化历史数据 + 预测结果
plt.figure(figsize=(14, 8))
# 绘制历史AQI数据
plt.plot(df.index, df['AQI'], label='历史数据', color='#1f77b4', alpha=0.7)
# 绘制未来7天预测
plt.plot(forecast_df.index, forecast_df['forecast'],
         label='未来7天预测', color='#d62728', linestyle='--', marker='o')
# 标记训练/测试集分界线
plt.axvline(x=train_data.index[-1], color='gray', linestyle=':', label='训练/测试分界线')
# 美化图表
plt.title('空气质量 AQI 时间序列预测 (ARIMA)', fontsize=14)
plt.xlabel('日期', fontsize=12)
plt.ylabel('AQI 指数', fontsize=12)
plt.grid(True, alpha=0.3)
plt.legend(loc='upper right')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print("✅ 预测结果可视化完成！")


# 对测试集进行滚动预测（推荐）
test_predictions = []
test_ci = []
history = train_data.copy()

for t in range(len(test_data)):
    model = ARIMA(history, order=(p, d, q))
    fitted = model.fit()
    pred = fitted.forecast(steps=1).iloc[0]
    test_predictions.append(pred)
    # 滚动更新历史数据
    history = pd.concat([history, pd.Series([test_data.iloc[t]], index=[test_data.index[t]])])

test_predictions = pd.Series(test_predictions, index=test_data.index)

# 2. 模型评估
mae = mean_absolute_error(test_data, test_predictions)
rmse = np.sqrt(mean_squared_error(test_data, test_predictions))
print(f"测试集 MAE: {mae:.2f}")
print(f"测试集 RMSE: {rmse:.2f}")

# 3. 可视化测试集结果
plt.figure(figsize=(14, 7))
plt.plot(train_data.index, train_data, label='训练集', color='blue', alpha=0.7)
plt.plot(test_data.index, test_data, label='测试集真实值', color='green', alpha=0.7)
plt.plot(test_data.index, test_predictions, label='测试集预测值', color='red', linestyle='--')
plt.axvline(train_data.index[-1], color='k', linestyle=':')
plt.title('ARIMA 测试集预测结果')
plt.xlabel('日期')
plt.ylabel('AQI')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

