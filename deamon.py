import time
from qtl.result import Experiments
from heart_bit4ai import sent_msg



while True:
    experiments = Experiments('model-results', 'precoding').sweep()
    total = 0
    existing = 0
    setup_list = [('9', '4'), ('6', '6'), ('4', '9'), ('2', '18')]
    msg = ""
    for setup in setup_list:
        missing_info = experiments.find_missing_combinations({"L": [setup[0],], "N": [setup[1],], "ridge_weight": ['0', '0.002', '0.0025', '0.005', '0.01']})
        total = missing_info['total_possible_combinations']
        existing = missing_info['existing_combinations']
        msg += '('+setup[0]+','+setup[1]+') '+f'{existing}/{total}=.{int(100*existing/total)} '
    sent_msg('token.txt', msg)
    time.sleep(1800)
