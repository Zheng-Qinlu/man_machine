import pymysql
from datetime import datetime

# 数据库配置
config = {
    'host': '47.120.38.169',
    'port': 3306,
    'user': 'root',
    'password': 'hxy123456',
    'db': 'campus_safety',
    'charset': 'utf8mb4',
    'cursorclass': pymysql.cursors.DictCursor
}

# 插入数据的函数
def insert_data(img_url, camera, address, appeal_content, appellant, staff_number, school):
    # 当前时间，用于create_time和solve_time字段
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    # 连接数据库
    connection = pymysql.connect(**config)
    try:
        with connection.cursor() as cursor:
            # 创建插入SQL语句
            sql = '''
            INSERT INTO danger_situation (create_time, address, camera, img_url, appeal_state, 
                                          solve_person, is_solved, appeal_content, appellant, 
                                          staff_number, alarm_id, school, solve_time)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            '''
            # 执行SQL语句
            cursor.execute(sql, (now, address, camera, img_url, 0, None, 0,
                                 appeal_content, appellant, staff_number, None, school, now))
            # 提交事务
            connection.commit()
    finally:
        connection.close()

# 调用函数示例
# insert_data(
#     img_url='https://image.familystudy.cn/image/jxfruit/%E7%8E%89%E8%8F%87%E7%99%BD%E7%93%9C.webp',
#     camera='摄像头4',
#     address='畅远楼',
#     appeal_content='有问题',
#     appellant='yzy',
#     staff_number='12345',
#     school='高校一号'
# )
