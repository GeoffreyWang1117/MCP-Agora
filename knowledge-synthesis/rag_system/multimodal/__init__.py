"""
Multimodal RAG System
多模态RAG系统 - 支持图片、表格等多种模态
"""

from .image_processor import ImageProcessor, ImageDescription
from .table_extractor import TableExtractor, ExtractedTable
from .multimodal_embedder import MultimodalEmbedder

__all__ = [
    "ImageProcessor",
    "ImageDescription",
    "TableExtractor",
    "ExtractedTable",
    "MultimodalEmbedder",
]
