# -*- coding: utf-8 -*-
"""\u5c0f\u5de5\u5177 (\u955c\u50cf lateral_docking/src/tools.py)\u3002"""
import os


def count_files_in_directory(directory_path):
    """\u7edf\u8ba1\u8f93\u51fa\u5b50\u76ee\u5f55\u4e2d\u7684\u6587\u4ef6\u6570, \u4e0d\u5b58\u5728\u5219\u521b\u5efa\u3002"""
    raw_data_dir = os.path.join(directory_path, "raw_data")
    output_data_dir = os.path.join(directory_path, "output_data")
    traj_data_dir = os.path.join(directory_path, "traj_data")

    for d in [raw_data_dir, output_data_dir, traj_data_dir]:
        os.makedirs(d, exist_ok=True)

    try:
        raw = len([n for n in os.listdir(raw_data_dir)
                   if os.path.isfile(os.path.join(raw_data_dir, n))])
        out = len([n for n in os.listdir(output_data_dir)
                   if os.path.isfile(os.path.join(output_data_dir, n))])
        traj = len([n for n in os.listdir(traj_data_dir)
                    if os.path.isfile(os.path.join(traj_data_dir, n))])
        return (raw, out, traj)
    except Exception as e:
        print(f"Error counting files in {directory_path}: {e}")
        return (0, 0, 0)
