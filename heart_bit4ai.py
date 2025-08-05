import requests
import time
import sys
from pynvml import *


def get_gpu_memory():
    try:
        nvmlInit()
        device_count = nvmlDeviceGetCount()

        msg = ""

        for i in range(device_count):
            handle = nvmlDeviceGetHandleByIndex(i)
            info = nvmlDeviceGetMemoryInfo(handle)
            msg += f"GPU{i}"
            msg += f" total:{info.total / 1024 ** 3:.1f}G"
            msg += f" used:{info.used / 1024 ** 3:.1f}G"
            msg += f" ratio: {info.used / info.total * 100:.2f}%"

        nvmlShutdown()
    except NVMLError as error:
        msg += f"Error: {error}"
    return msg


def sent_msg(token_path, msg: str):
    with open(token_path, 'r', encoding='utf-8') as f:
        token = f.read()
    headers = {
        "Authorization": token}
    resp = requests.post("https://www.autodl.com/api/v1/wechat/message/send",
                         json={
                             "title": "heart bit",
                             "name": msg
                         }, headers=headers)


if __name__ == '__main__':
    start = time.time()
    while True:
        point = time.time()
        if point - start > int(sys.argv[3]):
            sent_msg(sys.argv[1], 'Heart Bit ('+sys.argv[2]+') '+f' {get_gpu_memory()}')
            # print(sys.argv[1], sys.argv[2])
            start = time.time()
        else:
            time.sleep(int(sys.argv[4]))
