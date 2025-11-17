"""
Image Processor for Multimodal RAG
图片处理器 - 从文档中提取和理解图片
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import logging
import base64
import io

logger = logging.getLogger(__name__)


@dataclass
class ImageDescription:
    """图片描述"""
    image_id: str
    page_number: int
    description: str
    caption: str
    image_type: str  # "figure", "diagram", "chart", "screenshot"
    metadata: Dict[str, Any] = field(default_factory=dict)
    base64_image: Optional[str] = None


class ImageProcessor:
    """
    图片处理器

    功能：
    - 从PDF提取图片
    - 生成图片描述（使用视觉模型）
    - 提取图片标题
    - 图片分类
    """

    def __init__(
        self,
        use_vision_model: bool = True,
        vision_model_name: str = "gpt-4-vision-preview",
    ):
        """
        初始化图片处理器

        Args:
            use_vision_model: 是否使用视觉模型生成描述
            vision_model_name: 视觉模型名称
        """
        self.use_vision_model = use_vision_model
        self.vision_model_name = vision_model_name

        self._stats = {
            "images_processed": 0,
            "descriptions_generated": 0,
            "captions_extracted": 0,
        }

        logger.info(f"Image processor initialized: vision_model={use_vision_model}")

    async def extract_images_from_pdf(
        self,
        pdf_path: str,
        min_size: int = 100,
    ) -> List[Dict[str, Any]]:
        """
        从PDF提取图片

        Args:
            pdf_path: PDF文件路径
            min_size: 最小图片尺寸（像素）

        Returns:
            图片信息列表
        """
        try:
            import fitz  # PyMuPDF

            doc = fitz.open(pdf_path)
            images = []

            for page_num in range(len(doc)):
                page = doc[page_num]
                image_list = page.get_images()

                for img_index, img in enumerate(image_list):
                    xref = img[0]
                    base_image = doc.extract_image(xref)

                    # 检查图片尺寸
                    if base_image["width"] < min_size or base_image["height"] < min_size:
                        continue

                    # 保存图片信息
                    images.append({
                        "page": page_num + 1,
                        "index": img_index,
                        "width": base_image["width"],
                        "height": base_image["height"],
                        "image_bytes": base_image["image"],
                        "ext": base_image["ext"],
                    })

            doc.close()

            logger.info(f"Extracted {len(images)} images from {pdf_path}")
            return images

        except ImportError:
            logger.error("PyMuPDF not installed. Install with: pip install PyMuPDF")
            return []
        except Exception as e:
            logger.error(f"Failed to extract images: {e}")
            return []

    async def generate_description(
        self,
        image_bytes: bytes,
        llm_adapter=None,
    ) -> str:
        """
        生成图片描述

        Args:
            image_bytes: 图片字节
            llm_adapter: LLM适配器（需支持视觉）

        Returns:
            图片描述
        """
        if not self.use_vision_model or not llm_adapter:
            return "Image description not available (vision model disabled)"

        try:
            # 转换为base64
            base64_image = base64.b64encode(image_bytes).decode('utf-8')

            # 使用视觉模型生成描述
            messages = [
                {
                    "role": "system",
                    "content": "You are an expert at describing images from academic papers and technical documents."
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": """Describe this image in detail. Focus on:
1. What type of image is it? (diagram, chart, screenshot, figure, etc.)
2. What does it show or illustrate?
3. Key elements and their relationships
4. Any text, labels, or annotations visible

Be concise but comprehensive (2-3 sentences)."""
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ]

            response = await llm_adapter.complete(messages)
            description = response.content

            self._stats["descriptions_generated"] += 1

            logger.debug(f"Generated description: {description[:100]}...")

            return description

        except Exception as e:
            logger.error(f"Failed to generate image description: {e}")
            return f"Error generating description: {str(e)}"

    def extract_caption(
        self,
        text_near_image: str,
    ) -> str:
        """
        从图片附近的文本提取标题

        Args:
            text_near_image: 图片附近的文本

        Returns:
            图片标题
        """
        import re

        # 查找常见的图片标题模式
        patterns = [
            r'Figure\s+\d+[:.]\s*(.+?)(?:\n|$)',
            r'Fig\.\s*\d+[:.]\s*(.+?)(?:\n|$)',
            r'Image\s+\d+[:.]\s*(.+?)(?:\n|$)',
            r'Diagram\s+\d+[:.]\s*(.+?)(?:\n|$)',
        ]

        for pattern in patterns:
            match = re.search(pattern, text_near_image, re.IGNORECASE)
            if match:
                caption = match.group(1).strip()
                self._stats["captions_extracted"] += 1
                return caption

        return ""

    def classify_image_type(
        self,
        description: str,
        caption: str,
    ) -> str:
        """
        分类图片类型

        Args:
            description: 图片描述
            caption: 图片标题

        Returns:
            图片类型
        """
        text = (description + " " + caption).lower()

        # 简单的关键词匹配
        if any(word in text for word in ["chart", "graph", "plot", "bar", "line"]):
            return "chart"
        elif any(word in text for word in ["diagram", "flowchart", "architecture"]):
            return "diagram"
        elif any(word in text for word in ["screenshot", "interface", "ui"]):
            return "screenshot"
        elif any(word in text for word in ["table", "matrix"]):
            return "table"
        else:
            return "figure"

    async def process_images(
        self,
        pdf_path: str,
        llm_adapter=None,
        extract_text_func=None,
    ) -> List[ImageDescription]:
        """
        处理PDF中的所有图片

        Args:
            pdf_path: PDF路径
            llm_adapter: LLM适配器
            extract_text_func: 提取文本的函数

        Returns:
            图片描述列表
        """
        # 提取图片
        images = await self.extract_images_from_pdf(pdf_path)

        image_descriptions = []

        for i, img_info in enumerate(images):
            logger.info(f"Processing image {i+1}/{len(images)}...")

            # 生成描述
            description = await self.generate_description(
                img_info["image_bytes"],
                llm_adapter,
            )

            # 提取标题（如果提供了文本提取函数）
            caption = ""
            if extract_text_func:
                try:
                    text_near = extract_text_func(
                        img_info["page"],
                        img_info.get("bbox")
                    )
                    caption = self.extract_caption(text_near)
                except:
                    pass

            # 分类
            image_type = self.classify_image_type(description, caption)

            # 创建ImageDescription
            image_desc = ImageDescription(
                image_id=f"image_{img_info['page']}_{img_info['index']}",
                page_number=img_info["page"],
                description=description,
                caption=caption,
                image_type=image_type,
                metadata={
                    "width": img_info["width"],
                    "height": img_info["height"],
                    "format": img_info["ext"],
                },
            )

            image_descriptions.append(image_desc)
            self._stats["images_processed"] += 1

        logger.info(f"Processed {len(image_descriptions)} images")

        return image_descriptions

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return self._stats
