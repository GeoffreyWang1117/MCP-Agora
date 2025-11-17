"""
Similarity Metrics for RAG System
相似度计算工具
"""

from typing import List
import math


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """
    计算余弦相似度

    Args:
        vec1: 向量1
        vec2: 向量2

    Returns:
        相似度分数 [-1, 1]
    """
    if len(vec1) != len(vec2):
        raise ValueError(f"Vector dimensions don't match: {len(vec1)} vs {len(vec2)}")

    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    magnitude1 = math.sqrt(sum(a * a for a in vec1))
    magnitude2 = math.sqrt(sum(b * b for b in vec2))

    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0

    return dot_product / (magnitude1 * magnitude2)


def euclidean_distance(vec1: List[float], vec2: List[float]) -> float:
    """
    计算欧氏距离

    Args:
        vec1: 向量1
        vec2: 向量2

    Returns:
        距离（越小越相似）
    """
    if len(vec1) != len(vec2):
        raise ValueError(f"Vector dimensions don't match: {len(vec1)} vs {len(vec2)}")

    return math.sqrt(sum((a - b) ** 2 for a, b in zip(vec1, vec2)))


def dot_product(vec1: List[float], vec2: List[float]) -> float:
    """
    计算点积

    Args:
        vec1: 向量1
        vec2: 向量2

    Returns:
        点积值
    """
    if len(vec1) != len(vec2):
        raise ValueError(f"Vector dimensions don't match: {len(vec1)} vs {len(vec2)}")

    return sum(a * b for a, b in zip(vec1, vec2))


def manhattan_distance(vec1: List[float], vec2: List[float]) -> float:
    """
    计算曼哈顿距离

    Args:
        vec1: 向量1
        vec2: 向量2

    Returns:
        距离（越小越相似）
    """
    if len(vec1) != len(vec2):
        raise ValueError(f"Vector dimensions don't match: {len(vec1)} vs {len(vec2)}")

    return sum(abs(a - b) for a, b in zip(vec1, vec2))
