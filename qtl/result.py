import os
import re
import json
import numpy as np
from pprint import pprint


def remove_empty_leaves(d):
    """
    递归删除嵌套字典中所有以空字典作为叶子节点的分支

    参数:
        d (dict): 输入的嵌套字典

    返回:
        dict: 清理后的字典
    """
    if not isinstance(d, dict):
        return d

    to_remove = []
    for key, value in d.items():
        if isinstance(value, dict):
            # 递归处理子字典
            d[key] = remove_empty_leaves(value)
            # 如果处理后子字典为空，则标记为待删除
            if not d[key]:
                to_remove.append(key)

    # 删除所有标记为空的键
    for key in to_remove:
        del d[key]

    return d


result_files = ['parameters.json', 'results.json', 'test_cost_list.txt', 'test_mse_list.txt', 'test_ridge_list.txt', 'train_loss_list.txt', 'train_loss_mse_list.txt', 'train_loss_ridge_list.txt']
key_list = ['N_cdf', 'N_sim', 'L', 'N', 'K', 'ratio', 'ridge_weight', 'loss_name']


class Experiments:
    def __init__(self, root, scenario):
        self.root = root
        self.scenario = scenario
        self.experiments_list = []
        self.experiments_dict = {}
        self.experiments_result = {}
        self.lack_info = None
        self.lack_key = None

    def get(self, param_list):
        path = self.experiments_dict
        for param in param_list:
            path = path.get(param)
        return path

    def fill(self):
        self.experiments_result = self.experiments_dict.copy()
        for path in self.experiments_list:
            for file_idx, file_name in enumerate(result_files):
                data = get_result(path, file_name)
                key_list = Experiments.analyze(path)
                target = self.experiments_result
                target_pre = self.experiments_result
                for key in key_list:
                    target_pre = target
                    target = target[key]
                if file_idx == 0:
                    target_pre[key_list[-1]] = {}
                    target = target_pre[key_list[-1]]
                target[file_name] = data
        return self

    @classmethod
    def analyze(cls, path):
        loss_name = os.path.basename(path)
        path = os.path.dirname(path)
        weight_name = os.path.basename(path)
        path = os.path.dirname(path)
        ratio_name = os.path.basename(path)
        path = os.path.dirname(path)
        k_name = os.path.basename(path)
        path = os.path.dirname(path)
        n_name = os.path.basename(path)
        path = os.path.dirname(path)
        l_name = os.path.basename(path)
        path = os.path.dirname(path)
        cdf_sim = os.path.basename(path)
        N_cdf, N_sim = re.findall(r'\d+', cdf_sim)
        N_cdf, N_sim = str(N_cdf), str(N_sim)
        return [N_cdf, N_sim, l_name[1:], n_name[1:], k_name[1:], ratio_name[5:], weight_name[12:], loss_name[5:]]

    def sweep(self):
        root_path = os.path.join(self.root, self.scenario)
        for cdf_sim in os.listdir(root_path):
            N_cdf, N_sim = re.findall(r'\d+', cdf_sim)
            N_cdf, N_sim = str(N_cdf), str(N_sim)
            if self.experiments_dict.get(N_cdf) is None:
                self.experiments_dict[N_cdf] = {N_sim: {}}
            else:
                self.experiments_dict[N_cdf][N_sim] = {}
            for l_name in os.listdir(os.path.join(root_path, cdf_sim)):
                L = l_name[1:]
                self.experiments_dict[N_cdf][N_sim][L] = {}
                for n_name in os.listdir(os.path.join(root_path, cdf_sim, l_name)):
                    N = n_name[1:]
                    self.experiments_dict[N_cdf][N_sim][L][N] = {}
                    for k_name in os.listdir(os.path.join(root_path, cdf_sim, l_name, n_name)):
                        K = k_name[1:]
                        self.experiments_dict[N_cdf][N_sim][L][N][K] = {}
                        for ratio_name in os.listdir(os.path.join(root_path, cdf_sim, l_name, n_name, k_name)):
                            ratio = ratio_name[5:]
                            self.experiments_dict[N_cdf][N_sim][L][N][K][ratio] = {}
                            for weight_name in os.listdir(os.path.join(root_path, cdf_sim, l_name, n_name, k_name, ratio_name)):
                                ridge_weight = weight_name[12:]
                                self.experiments_dict[N_cdf][N_sim][L][N][K][ratio][ridge_weight] = {}
                                for loss_name in os.listdir(os.path.join(root_path, cdf_sim, l_name, n_name, k_name, ratio_name, weight_name)):
                                    loss = loss_name[5:]
                                    # if os.path.exists(os.path.join(root_path, cdf_sim, l_name, n_name, k_name, ratio_name, weight_name, loss, 'test_cost_list.txt')) is False:
                                    #     continue
                                    self.experiments_dict[N_cdf][N_sim][L][N][K][ratio][ridge_weight][loss] = os.path.join(root_path, cdf_sim, l_name, n_name, k_name, ratio_name, weight_name, loss_name)
                                    self.experiments_list.append(os.path.join(root_path, cdf_sim, l_name, n_name, k_name, ratio_name, weight_name, loss_name))
        for path in self.experiments_list.copy():
            for file_name in result_files:
                if os.path.exists(os.path.join(path, file_name)) is False:
                    self.experiments_list.remove(path)
                    key_list = self.analyze(path)
                    key_list_pre, key_last = key_list[:-1], key_list[-1]
                    dict_tmp = self.experiments_dict
                    for key in key_list_pre:
                        dict_tmp = dict_tmp[key]
                    dict_tmp.pop(key_last)
                    break
        self.experiments_dict = remove_empty_leaves(self.experiments_dict)
        for path in self.experiments_list.copy():
            key_list = self.analyze(path)
            dict_tmp = self.experiments_dict
            for key in key_list:
                dict_tmp = dict_tmp.get(key)
                if dict_tmp is None:
                    self.experiments_list.remove(path)
                    break
        return self

    def get_comparison(self, N_cdf, N_sim, L, N, K, ratio, ridge_weight, loss_name, compared_key, comparison_content=None):
        comparison = {key: None for key in eval(compared_key)}
        check_param_list = ['N_cdf', 'N_sim', 'L', 'N', 'K', 'ratio', 'ridge_weight', 'loss_name']
        check_param_list.remove(compared_key)
        all_str = True
        for param in check_param_list:
            all_str = all_str and isinstance(eval(param), str)
        if all_str is False or isinstance(eval(compared_key), list) is False:
            return None

        # 获取要比较的参数的所有可能值
        compared_values = eval(compared_key)

        # 遍历每个要比较的值
        for value in compared_values:
            # 构建参数访问路径
            access_path = self.experiments_result
            # 按照固定顺序访问各级字典
            params_order = ['N_cdf', 'N_sim', 'L', 'N', 'K', 'ratio', 'ridge_weight', 'loss_name']
            for param in params_order:
                if param == compared_key:
                    # 对于要比较的参数，使用当前遍历的值
                    access_path = access_path[value]
                else:
                    # 对于固定参数，使用传入的值
                    access_path = access_path[eval(param)]
            # 将结果存入comparison字典
            comparison[value] = access_path
        if comparison_content is not None:
            for key in comparison:
                comparison[key] = comparison[key][comparison_content]
        return comparison

    def find_missing_combinations(self, fixed_params_ranges=None):
        """
        增强版：在指定某些参数的取值范围时，找出其他参数的组合以及缺失情况

        参数:
            fixed_params_ranges (dict): 固定参数及其取值范围，例如 {
                'N_cdf': ['100', '200'],
                'N_sim': ['100'],
                'L': ['4', '8']
            }

        返回:
            dict: 包含可变参数的可能值、所有组合、现有组合和缺失组合的字典
        """
        if fixed_params_ranges == self.lack_key and self.lack_info is not None:
            return self.lack_info
        else:
            self.lack_info = fixed_params_ranges
        if fixed_params_ranges is None:
            fixed_params_ranges = {}
        # 定义所有参数的顺序
        all_params = ['N_cdf', 'N_sim', 'L', 'N', 'K', 'ratio', 'ridge_weight', 'loss_name']

        # 验证输入的固定参数
        for param in fixed_params_ranges:
            if param not in all_params:
                raise ValueError(f"Invalid parameter name: {param}. Must be one of {all_params}")
            if not isinstance(fixed_params_ranges[param], (list, tuple, set)):
                fixed_params_ranges[param] = [fixed_params_ranges[param]]

        # 确定可变参数
        variable_params = [p for p in all_params if p not in fixed_params_ranges]

        # 收集可变参数的可能值
        param_values = {p: set() for p in variable_params}

        # 遍历现有实验收集参数值（仅考虑符合固定参数范围的实验）
        for path in self.experiments_list:
            keys = self.analyze(path)
            current_params = dict(zip(all_params, keys))

            # 检查是否符合固定参数范围条件
            match = True
            for param, values in fixed_params_ranges.items():
                if current_params[param] not in values:
                    match = False
                    break

            if match:
                for p in variable_params:
                    param_values[p].add(current_params[p])

        # 转换为排序后的列表
        for p in param_values:
            param_values[p] = sorted(param_values[p])

        # 生成所有可能的可变参数组合
        from itertools import product
        all_combinations = list(product(*[param_values[p] for p in variable_params]))

        # 收集存在的组合
        existing_combinations = set()
        for path in self.experiments_list:
            keys = self.analyze(path)
            current_params = dict(zip(all_params, keys))

            # 检查是否符合固定参数范围条件
            match = True
            for param, values in fixed_params_ranges.items():
                if current_params[param] not in values:
                    match = False
                    break

            if match:
                # 只记录可变参数的组合
                combo = tuple(current_params[p] for p in variable_params)
                existing_combinations.add(combo)

        # 找出缺失的组合
        missing = []
        for combo in all_combinations:
            if combo not in existing_combinations:
                missing.append(combo)

        # 将缺失的组合转换为字典形式，便于阅读
        missing_dicts = []
        for combo in missing:
            missing_dict = {}
            for i, p in enumerate(variable_params):
                missing_dict[p] = combo[i]
            missing_dicts.append(missing_dict)

        # 计算固定参数范围内的所有可能组合
        fixed_combinations = list(product(*[fixed_params_ranges[p] for p in fixed_params_ranges]))
        param_values.update(fixed_params_ranges)
        self.lack_info = {
            'fixed_params_ranges': fixed_params_ranges,
            'variable_params': variable_params,
            'param_values': param_values,
            'total_possible_combinations': len(all_combinations) * len(fixed_combinations),
            'existing_combinations': len(existing_combinations) * len(fixed_combinations),
            'missing_combinations': missing_dicts,
            'missing_count': len(missing) * len(fixed_combinations),
            'variable_combinations': {
                'total': len(all_combinations),
                'existing': len(existing_combinations),
                'missing': len(missing)
            }
        }
        return self.lack_info

    def save_lacked_experiments_setups(self, json_name, fixed_params_ranges=None):
        missing_info = self.find_missing_combinations(fixed_params_ranges)
        setup_list = []
        for setup in missing_info['missing_combinations']:
            cfg = {
                "train": {"ratio": setup['ratio'], "sigma": setup['ridge_weight'], "loss": setup['loss_name']},
                "dataset": {"N_cdf": setup['N_cdf'], "N_sim": setup['N_sim'], "L": setup['L'], "N": setup['N'], "K": setup['K']}
            }
            setup_list.append(cfg)
        with open(os.path.join('config', 'model-train', json_name), 'w', encoding='utf-8') as f:
            json.dump(setup_list, f, indent=4)


def get_result(root, file_name):
    # if os.path.exists(os.path.join(root, file_name)):
    #     with open(os.path.join(root, file_name), 'r', encoding='utf-8') as f:
    #         data = json.load(f)
    # else:
    #     data = None
    with open(os.path.join(root, file_name), 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def sort_dict(dict_target):
    dict_sorted = {}
    for key in key_list:
        dict_sorted[key] = dict_target[key]
    return dict_sorted


def dict2list(dict_target):
    return [dict_target[key] for key in key_list]


def list2dict(list_target):
    return {key: list_target[idx] for idx, key in enumerate(key_list)}


if __name__ == '__main__':
    experiments = Experiments('model-results', 'precoding').sweep().fill()
    # comparison = experiments.get_comparison('100', '100', '4', '9', '12', '0', '0', ['origin', 'team'], 'loss_name', 'test_cost_list.txt')
    missing_info = experiments.find_missing_combinations()
    print("Parameter values:")
    pprint(missing_info['param_values'])
    print(f"\nTotal possible combinations: {missing_info['total_possible_combinations']}")
    print(f"Existing combinations: {missing_info['existing_combinations']}")
    print(f"Missing combinations: {missing_info['missing_count']}")
    print("\nSome missing combinations:")
    pprint(missing_info['missing_combinations'][:5])  # 打印前5个缺失组合
    experiments.save_lacked_experiments_setups('test.json')
    print('done.')
