from qtl.result import Experiments
from pprint import pprint
import argparse


parser = argparse.ArgumentParser()
parser.add_argument('-s', '--single', action='store_true', help='calculate a single setup')
parser.add_argument('-l', help='specified L number')
parser.add_argument('-n', help='specified N number')
args = parser.parse_args()


experiments = Experiments('model-results', 'precoding').sweep()
total = 0
existing = 0
setup_list = [('2', '18'), ('4', '9'), ('6', '6'), ('9', '4')] if args.single is False else [(args.l, args.n),]
for setup in setup_list:
    missing_info = experiments.find_missing_combinations({"L": [setup[0],], "N": [setup[1],], "ridge_weight": ['0', '0.002', '0.0025', '0.005', '0.01']})
    total += missing_info['total_possible_combinations']
    existing += missing_info['existing_combinations']
if args.single:
    pprint(missing_info['param_values'])
print(existing, '/', total, '=')
print(existing / total)
