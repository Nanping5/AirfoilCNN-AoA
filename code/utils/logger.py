"""
Logging utility module
"""

import os
import logging
from datetime import datetime


def setup_logger(name='airfoil_cnn', log_dir='outputs/logs', level=logging.INFO):
    """
    设置日志记录器

    Args:
        name: 日志器名称
        log_dir: 日志保存目录
        level: 日志级别

    Returns:
        logger: 配置好的日志记录器
    """
    # 创建日志目录
    os.makedirs(log_dir, exist_ok=True)

    # 创建日志器
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # 避免重复添加handler
    if logger.handlers:
        return logger

    # 日志格式
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件处理器
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'training_{timestamp}.log')
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.info(f"日志文件: {log_file}")

    return logger


def get_logger(name='airfoil_cnn'):
    """获取日志记录器"""
    return logging.getLogger(name)


def create_output_dirs(base_dir='outputs'):
    """
    创建输出目录结构

    Args:
        base_dir: 基础输出目录
    """
    dirs = [
        os.path.join(base_dir, 'models'),
        os.path.join(base_dir, 'figures'),
        os.path.join(base_dir, 'logs'),
        os.path.join(base_dir, 'reports')
    ]

    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)


if __name__ == "__main__":
    # 测试日志
    logger = setup_logger()
    logger.info("测试信息日志")
    logger.warning("测试警告日志")
    logger.error("测试错误日志")
