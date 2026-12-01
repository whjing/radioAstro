"""
RadioAstro - log.py
统一日志管理模块
"""
import logging
import sys
from typing import Optional

# 捕获 Python 的 warnings (比如 Astropy 经常报的 WCS 警告)
logging.captureWarnings(True)

def get_logger(
    name: str = "radioastro",
    verbosity: int = 1,
    filename: Optional[str] = None
) -> logging.Logger:
    """
    获取配置好的 Logger。
    
    参数:
    - name: Logger 的名称
    - verbosity: 0 (WARNING), 1 (INFO), 2+ (DEBUG)
    - filename: 如果提供，将日志同时输出到该文件
    """
    logger = logging.getLogger(name)
    
    # 避免在多次 import 时重复添加 Handler 导致日志重复打印
    if logger.hasHandlers():
        return logger

    # 解析 Verbosity 初始级别
    if verbosity <= 0:
        level = logging.WARNING
    elif verbosity == 1:
        level = logging.INFO
    else:
        level = logging.DEBUG
        
    # 核心：这里的级别设定是整个日志流的唯一“总闸”
    logger.setLevel(level)

    # 统一的格式化器
    formatter = logging.Formatter(
        fmt="%(asctime)s.%(msecs)03d | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # 1. 终端处理器 (Console Handler)
    console_handler = logging.StreamHandler(sys.stdout)
    # 关键修改：设为 NOTSET，使其不进行二次过滤，完全听从 logger.setLevel 的指挥
    console_handler.setLevel(logging.NOTSET)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 2. 文件处理器 (File Handler) - 可选
    if filename:
        file_handler = logging.FileHandler(filename=filename, mode='a', encoding='utf-8')
        # 同样设为 NOTSET，使文件输出和终端输出保持严格同步
        file_handler.setLevel(logging.NOTSET) 
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger

# 预实例化一个默认的全局 logger 供其他模块直接导入
logger = get_logger(verbosity=1)