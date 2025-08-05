import requests
import numpy as np
import time
from hydra.core.hydra_config import HydraConfig


def calculate_combinations(arg_list):
    # 获取所有不以-或--开头且包含=的参数
    params = [arg for arg in arg_list
              if not arg.startswith('-') and '=' in arg]

    if not params:
        return 0

    # 提取每个参数=后面的部分，并按,分割
    values_list = []
    for param in params:
        _, values = param.split('=', 1)
        values = [v.strip() for v in values.split(',') if v.strip()]
        if values:
            values_list.append(values)

    if not values_list:
        return 0

    # 计算组合总数（各参数值数量的乘积）
    total_combinations = 1
    for values in values_list:
        total_combinations *= len(values)

    return HydraConfig.get().job.num, total_combinations


def sent_msg(token_path, msg: str, p=None):
    if p is not None:
        np.random.seed(time.time())
        if np.random.uniform() > p:
            return
    with open(token_path, 'r', encoding='utf-8') as f:
        token = f.read()
    headers = {
        "Authorization": token}
    resp = requests.post("https://www.autodl.com/api/v1/wechat/message/send",
                         json={
                             "title": "heart bit",
                             "name": msg
                         }, headers=headers)
