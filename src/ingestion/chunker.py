# 语义分块模块
"""
将文本内容按语义进行智能分块
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import re
from dataclasses import dataclass

@dataclass
class Chunk:
    """分块数据类"""
    id: str
    content: str
    start_pos: int
    end_pos: int
    chunk_type: str
    metadata: Dict[str, Any] = None

class BaseChunker(ABC):
    """基础分块器抽象类"""

    @abstractmethod
    def chunk(self, content: str, metadata: Optional[Dict] = None) -> List[Chunk]:
        """将内容分块"""
        pass

class SemanticChunker(BaseChunker):
    """语义分块器
    基于语义连贯性进行分块，保持上下文完整性
    """

    def __init__(self,
                 max_chunk_size: int = 300,
                 min_chunk_size: int = 50,
                 overlap_size: int = 20):
        """
        初始化语义分块器

        Args:
            max_chunk_size: 最大分块长度（词数）
            min_chunk_size: 最小区块长度（词数）
            overlap_size: 分块重叠长度（词数）
        """
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.overlap_size = overlap_size

    def chunk(self, content: str, metadata: Optional[Dict] = None) -> List[Chunk]:
        """语义分块主逻辑"""

        # 1. 预处理
        content = self._preprocess(content)

        # 2. 句子分割
        sentences = self._split_sentences(content)

        if not sentences:
            return [Chunk(
                id="chunk_001",
                content=content,
                start_pos=0,
                end_pos=len(content),
                chunk_type="single",
                metadata=metadata or {}
            )]

        # 3. 计算句子嵌入相似度（简化版）
        sentence_scores = self._calculate_sentence_importance(sentences)

        # 4. 基于相似度和内容结构分块
        chunks = self._create_semantic_chunks(
            sentences,
            sentence_scores,
            metadata
        )

        return chunks

    def _preprocess(self, content: str) -> str:
        """内容预处理"""
        # 统一换行符
        content = content.replace('\r\n', '\n')
        # 移除多余空白，但保留段落分隔（双换行）
        content = re.sub(r'(?<!\n)\n(?!\n)', ' ', content)  # 单换行变空格
        content = re.sub(r'[ \t]+', ' ', content)  # 多空格变单空格
        return content.strip()

    def _split_sentences(self, content: str) -> List[Dict[str, Any]]:
        """将内容分割为句子，保留位置信息"""

        # 使用多种模式分割句子
        patterns = [
            r'[.!?]+\s+',  # 英文句号、感叹号、问号
            r'[。！？]+\s*',  # 中文句号、感叹号、问号
            r'\n\s*\n',  # 段落分隔
            r';\s+',  # 分号
        ]

        sentences = []
        current_pos = 0

        # 先按段落分割
        paragraphs = content.split('\n\n')

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # 在段落内按句子分割
            para_sentences = re.split(r'([.!?。！？]+)', para)

            # 合并标点和句子
            merged_sentences = []
            i = 0
            while i < len(para_sentences):
                if i + 1 < len(para_sentences) and para_sentences[i + 1] in '.!?。！？':
                    merged_sentences.append(para_sentences[i] + para_sentences[i + 1])
                    i += 2
                else:
                    merged_sentences.append(para_sentences[i])
                    i += 1

            # 记录位置信息
            for sentence in merged_sentences:
                sentence = sentence.strip()
                if sentence:
                    start_pos = content.find(sentence, current_pos)
                    if start_pos == -1:
                        start_pos = current_pos

                    end_pos = start_pos + len(sentence)
                    current_pos = end_pos

                    # 计算长度：中文用字符数，英文用词数
                    # 如果文本包含中文字符，用字符数更准确
                    has_chinese = bool(re.search(r'[\u4e00-\u9fff]', sentence))
                    if has_chinese:
                        length = len(sentence.replace(' ', ''))  # 中文字符数
                    else:
                        length = len(sentence.split())  # 英文词数

                    sentences.append({
                        'text': sentence,
                        'start_pos': start_pos,
                        'end_pos': end_pos,
                        'length': length
                    })

        return sentences

    def _calculate_sentence_importance(self, sentences: List[Dict]) -> List[float]:
        """计算句子重要性分数
        简化的重要性评估，实际可以使用更复杂的算法
        """

        scores = []
        total_length = sum(s['length'] for s in sentences)

        for i, sentence in enumerate(sentences):
            score = 1.0

            # 长度分数
            length_score = sentence['length'] / total_length
            score += length_score * 0.3

            # 位置分数（开头和结尾的句子更重要）
            position_score = 1.0 - (i / len(sentences)) * 0.5
            if i < 3:  # 前三句更重要
                position_score += 0.2
            if i > len(sentences) - 3:  # 后三句更重要
                position_score += 0.1
            score += position_score * 0.2

            # 关键词分数
            keyword_score = self._calculate_keyword_score(sentence['text'])
            score += keyword_score * 0.3

            # 标点符号分数（包含重要标点的句子）
            punctuation_score = self._calculate_punctuation_score(sentence['text'])
            score += punctuation_score * 0.2

            scores.append(score)

        # 归一化
        max_score = max(scores) if scores else 1.0
        min_score = min(scores) if scores else 0.0
        if max_score > min_score:
            scores = [(s - min_score) / (max_score - min_score) for s in scores]
        else:
            scores = [0.5 for _ in scores]

        return scores

    def _calculate_keyword_score(self, text: str) -> float:
        """计算关键词分数"""
        important_keywords = [
            '总结', '结论', '重要', '关键', '核心', '本质',
            '总结', '归纳', '概述', '要点', '重点',
            'because', 'therefore', 'however', 'conclusion',
            'important', 'key', 'main', 'summary', 'critical'
        ]

        text_lower = text.lower()
        score = 0.0

        for keyword in important_keywords:
            if keyword in text_lower:
                score += 0.1

        return min(score, 1.0)

    def _calculate_punctuation_score(self, text: str) -> float:
        """计算标点符号分数"""
        important_punctuations = ['：', ':', '；', ';', '——', '—']
        score = 0.0

        for punct in important_punctuations:
            if punct in text:
                score += 0.05

        return min(score, 1.0)

    def _create_semantic_chunks(self,
                                sentences: List[Dict],
                                sentence_scores: List[float],
                                metadata: Optional[Dict]) -> List[Chunk]:
        """创建语义分块"""

        chunks = []
        current_chunk = []
        current_length = 0
        chunk_id = 1

        for i, (sentence, score) in enumerate(zip(sentences, sentence_scores)):
            # 添加到当前分块
            current_chunk.append(sentence)
            current_length += sentence['length']

            # 判断是否应该结束当前分块
            should_split = False

            # 1. 长度达到上限
            if current_length >= self.max_chunk_size:
                should_split = True

            # 2. 当前句子是重要句子，且分块长度适中
            elif (score > 0.7 and current_length >= self.min_chunk_size and
                  len(current_chunk) > 3):
                should_split = True

            # 3. 句子边界检测（重要句子之间的自然分割点）
            elif (i < len(sentences) - 1 and
                  score > 0.8 and
                  sentence['length'] > 20 and
                  current_length >= self.min_chunk_size):
                # 检查下一句是否也是重要句子
                next_score = sentence_scores[i + 1]
                if next_score > 0.8:
                    should_split = True

            # 4. 段落边界
            elif '\n' in sentence['text'] and current_length >= self.min_chunk_size:
                should_split = True

            # 创建分块
            if should_split or i == len(sentences) - 1:
                if current_chunk:
                    chunk = self._create_chunk(
                        current_chunk,
                        chunk_id,
                        metadata
                    )
                    chunks.append(chunk)
                    chunk_id += 1

                    # 重置当前分块，但保留一些重叠
                    overlap_count = min(len(current_chunk) // 3, 3)
                    if overlap_count > 0:
                        current_chunk = current_chunk[-overlap_count:]
                        current_length = sum(s['length'] for s in current_chunk)
                    else:
                        current_chunk = []
                        current_length = 0

        # 处理最后一个分块
        if current_chunk and len(chunks) == 0:
            chunk = self._create_chunk(current_chunk, chunk_id, metadata)
            chunks.append(chunk)

        return chunks

    def _create_chunk(self,
                     sentences: List[Dict],
                     chunk_id: int,
                     metadata: Optional[Dict]) -> Chunk:
        """创建分块对象"""

        # 合并句子内容
        content = ' '.join(s['text'] for s in sentences)

        # 计算位置
        start_pos = sentences[0]['start_pos']
        end_pos = sentences[-1]['end_pos']

        # 确定分块类型
        chunk_type = self._determine_chunk_type(sentences)

        # 构建元数据
        chunk_metadata = {
            'sentence_count': len(sentences),
            'word_count': sum(s['length'] for s in sentences),
            'avg_sentence_length': sum(s['length'] for s in sentences) / len(sentences),
            'chunk_type': chunk_type,
            **(metadata or {})
        }

        return Chunk(
            id=f"chunk_{chunk_id:03d}",
            content=content,
            start_pos=start_pos,
            end_pos=end_pos,
            chunk_type=chunk_type,
            metadata=chunk_metadata
        )

    def _determine_chunk_type(self, sentences: List[Dict]) -> str:
        """确定分块类型"""

        if not sentences:
            return "unknown"

        # 检查是否是引言
        first_sentences = ' '.join(s['text'] for s in sentences[:3]).lower()
        intro_keywords = ['介绍', '概述', '背景', '引言', 'this article', 'introduction']
        if any(keyword in first_sentences for keyword in intro_keywords):
            return "introduction"

        # 检查是否是结论
        last_sentences = ' '.join(s['text'] for s in sentences[-3:]).lower()
        conclusion_keywords = ['总结', '结论', '因此', '所以', 'conclusion', 'summary']
        if any(keyword in last_sentences for keyword in conclusion_keywords):
            return "conclusion"

        # 检查是否是代码块
        code_keywords = ['```', '代码', 'code', 'function', 'def ', 'class ']
        content = ' '.join(s['text'] for s in sentences)
        if any(keyword in content for keyword in code_keywords):
            return "code"

        # 检查是否是列表
        list_indicators = sum(1 for s in sentences if s['text'].strip().startswith(('-', '*', '+', '•')))
        if list_indicators > len(sentences) * 0.5:
            return "list"

        # 检查是否是问答
        qa_indicators = sum(1 for s in sentences if s['text'].strip().endswith('?'))
        if qa_indicators > 0:
            return "q&a"

        # 默认类型
        return "paragraph"

class FixedSizeChunker(BaseChunker):
    """固定大小分块器
    按照固定长度进行分块，支持重叠
    """

    def __init__(self,
                 chunk_size: int = 200,
                 overlap_size: int = 20):
        """
        初始化固定大小分块器

        Args:
            chunk_size: 分块长度（词数）
            overlap_size: 重叠长度（词数）
        """
        self.chunk_size = chunk_size
        self.overlap_size = overlap_size

    def chunk(self, content: str, metadata: Optional[Dict] = None) -> List[Chunk]:
        """固定大小分块"""

        words = content.split()
        chunks = []
        chunk_id = 1

        for i in range(0, len(words), self.chunk_size - self.overlap_size):
            chunk_words = words[i:i + self.chunk_size]
            if not chunk_words:
                continue

            chunk_content = ' '.join(chunk_words)
            start_pos = sum(len(w) + 1 for w in words[:i])  # +1 for spaces
            end_pos = start_pos + len(chunk_content)

            chunk = Chunk(
                id=f"chunk_{chunk_id:03d}",
                content=chunk_content,
                start_pos=start_pos,
                end_pos=end_pos,
                chunk_type="fixed",
                metadata={
                    'word_count': len(chunk_words),
                    'chunk_index': chunk_id - 1,
                    **(metadata or {})
                }
            )

            chunks.append(chunk)
            chunk_id += 1

            # 如果剩余单词不足一个完整分块，停止
            if i + self.chunk_size >= len(words):
                break

        return chunks

class ParagraphChunker(BaseChunker):
    """段落分块器
    按照自然段落进行分块
    """

    def chunk(self, content: str, metadata: Optional[Dict] = None) -> List[Chunk]:
        """段落分块"""

        # 按空行分割段落
        paragraphs = content.split('\n\n')
        chunks = []
        chunk_id = 1
        current_pos = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            start_pos = content.find(para, current_pos)
            if start_pos == -1:
                start_pos = current_pos

            end_pos = start_pos + len(para)
            current_pos = end_pos

            # 如果段落太长，进一步分割
            if len(para.split()) > 300:
                sub_chunks = self._split_long_paragraph(
                    para,
                    start_pos,
                    chunk_id,
                    metadata
                )
                chunks.extend(sub_chunks)
                chunk_id += len(sub_chunks)
            else:
                chunk = Chunk(
                    id=f"chunk_{chunk_id:03d}",
                    content=para,
                    start_pos=start_pos,
                    end_pos=end_pos,
                    chunk_type="paragraph",
                    metadata={
                        'word_count': len(para.split()),
                        'paragraph_index': chunk_id - 1,
                        **(metadata or {})
                    }
                )
                chunks.append(chunk)
                chunk_id += 1

        return chunks

    def _split_long_paragraph(self,
                             paragraph: str,
                             start_pos: int,
                             start_chunk_id: int,
                             metadata: Optional[Dict]) -> List[Chunk]:
        """分割长段落"""

        sentences = re.split(r'[.!?。！？]+', paragraph)
        sentences = [s.strip() for s in sentences if s.strip()]

        chunks = []
        chunk_id = start_chunk_id
        current_sentences = []
        current_length = 0

        for sentence in sentences:
            sentence_length = len(sentence.split())

            if current_length + sentence_length > 150 and current_sentences:
                # 创建分块
                chunk_content = '. '.join(current_sentences) + '.'
                chunk_start = start_pos + paragraph.find(current_sentences[0])
                chunk_end = chunk_start + len(chunk_content)

                chunk = Chunk(
                    id=f"chunk_{chunk_id:03d}",
                    content=chunk_content,
                    start_pos=chunk_start,
                    end_pos=chunk_end,
                    chunk_type="paragraph",
                    metadata={
                        'sentence_count': len(current_sentences),
                        'word_count': current_length,
                        **(metadata or {})
                    }
                )
                chunks.append(chunk)
                chunk_id += 1

                # 重置
                current_sentences = [sentence]
                current_length = sentence_length
            else:
                current_sentences.append(sentence)
                current_length += sentence_length

        # 处理剩余部分
        if current_sentences:
            chunk_content = '. '.join(current_sentences) + '.'
            chunk_start = start_pos + paragraph.find(current_sentences[0])
            chunk_end = chunk_start + len(chunk_content)

            chunk = Chunk(
                id=f"chunk_{chunk_id:03d}",
                content=chunk_content,
                start_pos=chunk_start,
                end_pos=chunk_end,
                chunk_type="paragraph",
                metadata={
                    'sentence_count': len(current_sentences),
                    'word_count': current_length,
                    **(metadata or {})
                }
            )
            chunks.append(chunk)

        return chunks

class ChunkerFactory:
    """分块器工厂"""

    def __init__(self):
        self.chunkers = {
            'semantic': SemanticChunker(),
            'fixed': FixedSizeChunker(),
            'paragraph': ParagraphChunker()
        }

    def get_chunker(self, chunker_type: str = 'semantic') -> BaseChunker:
        """获取分块器"""
        return self.chunkers.get(chunker_type, self.chunkers['semantic'])

    def chunk_content(self,
                     content: str,
                     chunker_type: str = 'semantic',
                     metadata: Optional[Dict] = None) -> List[Chunk]:
        """使用指定分块器分块内容"""
        chunker = self.get_chunker(chunker_type)
        return chunker.chunk(content, metadata)