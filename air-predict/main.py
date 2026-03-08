# 导入预测模块和数据库写入模块
from predict_process import forecast_df
from save_to_db import write_forecast_to_db

# 执行入库
write_forecast_to_db(forecast_df)
print("✅ 全部流程完成：预测 → 数据库写入！")
