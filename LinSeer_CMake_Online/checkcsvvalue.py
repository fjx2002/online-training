# -*- coding: utf-8 -*-

import pandas as pd

def process_csv(input_file, output_file, target_column='value'):
    # 读取CSV文件
    df = pd.read_csv(input_file)

    # 遍历数据并替换0值
    for i in range(1, len(df)):
        if df.loc[i, target_column] == 0:
            df.loc[i, target_column] = df.loc[i - 1, target_column]

    # 保存到新的CSV文件
    df.to_csv(output_file, index=False)

if __name__ == '__main__':
    input_file = input("please input in_csv file name: ")
    output_file = input(" please input out_csv file name: ")
    process_csv(input_file, output_file)
