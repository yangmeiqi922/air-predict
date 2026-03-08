import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
import pymysql
from datetime import datetime

# ---------------------- 1. 先造一个最小的 forecast_df 测试 ----------------------
forecast_df = pd.DataFrame({
    'date': pd.date_range(start='2026-03-09', periods=7, freq='D'),
    'forecast': [65.15, 82.61, 99.41, 93.10, 90.31, 88.56, 87.77]
})
forecast_df.set_index('date', inplace=True)

print("✅ 测试用 forecast_df 生成完成！")
print(forecast_df)

# ---------------------- 2. 数据库写入代码（最小版） ----------------------
db_config = {
    "host": "test-db-mysql.ns-d2ghbhw9.svc",
    "port": 3306,
    "user": "root",
    "password": "ymq819922",
    "database": "mydb",
    "charset": "utf8mb4"
}

def write_forecast_to_db(forecast_df):
    print("开始写入数据库...")
    try:
        conn = pymysql.connect(**db_config)
        cursor = conn.cursor()
        print("✅ 数据库连接成功！")
        
        truncate_sql = "TRUNCATE TABLE air_predict;"
        cursor.execute(truncate_sql)
        print("✅ 旧数据已清空！")
        
        insert_sql = "INSERT INTO air_predict (predict_time, pm25) VALUES (%s, %s);"
        data_list = []
        for date, row in forecast_df.iterrows():
            data_list.append((date.strftime('%Y-%m-%d %H:%M:%S'), round(row['forecast'], 2)))
        
        cursor.executemany(insert_sql, data_list)
        conn.commit()
        print(f"✅ 写入 {len(data_list)} 条数据成功！")
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if 'conn' in locals():
            conn.close()

write_forecast_to_db(forecast_df)
print("✅ 全部流程完成！")
