"""
AeroTool 路径配置 —— 全项目唯一的路径定义处
所有代码从这里 import,不要在其它地方硬编码绝对路径
"""
import os

# 项目根目录:以本文件位置为基准推算,不依赖硬编码路径
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 程序自带资源(随程序分发,不可由用户改变)
DATA_DIR     = os.path.join(PROJECT_ROOT, "data")
AIRFOIL_DIR  = os.path.join(DATA_DIR, "airfoils")

# 默认输出目录(用户产生的文件;打包后可改为用户文档目录)
OUTPUT_DIR   = os.path.join(PROJECT_ROOT, "outputs")
