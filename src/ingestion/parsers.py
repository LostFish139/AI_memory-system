# 多格式解析器
"""
支持多种无结构化信息输入的解析器模块
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any
import re
from datetime import datetime
import json

class BaseParser(ABC):
    """基础解析器抽象类"""

    @abstractmethod
    def parse(self, content: str, metadata: Optional[Dict] = None) -> Dict[str, Any]:
        """解析内容并返回结构化数据"""
        pass

    @abstractmethod
    def can_handle(self, content_type: str) -> bool:
        """判断是否能处理该类型的内容"""
        pass

class TextParser(BaseParser):
    """纯文本解析器"""

    def can_handle(self, content_type: str) -> bool:
        return content_type in ['text', 'plain', 'txt']

    def parse(self, content: str, metadata: Optional[Dict] = None) -> Dict[str, Any]:
        """解析纯文本内容"""

        # 提取标题（如果存在）
        lines = content.split('\n')
        title = lines[0].strip() if lines else ""
        if len(lines) > 1 and lines[0].strip() and not lines[1].strip():
            # 标题后有空行，认为是标题
            content_body = '\n'.join(lines[2:])
        else:
            content_body = content

        # 提取元数据
        extracted_metadata = {
            'word_count': len(content_body.split()),
            'line_count': len(lines),
            'has_code_blocks': '```' in content,
            'has_lists': bool(re.search(r'^\s*[-*+]\s', content, re.MULTILINE)),
            'has_headings': bool(re.search(r'^#+\s', content, re.MULTILINE)),
        }

        # 识别代码块
        code_blocks = self._extract_code_blocks(content)
        if code_blocks:
            extracted_metadata['code_blocks'] = code_blocks

        return {
            'title': title,
            'content': content_body,
            'metadata': {**extracted_metadata, **(metadata or {})},
            'chunks': self._create_chunks(content_body),
            'type': 'text'
        }

    def _extract_code_blocks(self, content: str) -> List[Dict]:
        """提取代码块"""
        code_blocks = []
        pattern = r'```(\w+)?\n(.*?)```'
        matches = re.findall(pattern, content, re.DOTALL)

        for match in matches:
            language = match[0] or 'unknown'
            code = match[1].strip()
            code_blocks.append({
                'language': language,
                'code': code,
                'length': len(code.split('\n'))
            })

        return code_blocks

    def _create_chunks(self, content: str) -> List[str]:
        """创建内容分块"""
        # 按段落分块
        paragraphs = content.split('\n\n')
        chunks = [p.strip() for p in paragraphs if p.strip()]

        # 如果段落太长，进一步分割
        refined_chunks = []
        for chunk in chunks:
            if len(chunk.split()) > 200:
                # 按句子分割
                sentences = re.split(r'[.!?]+\s+', chunk)
                current_chunk = []
                current_length = 0

                for sentence in sentences:
                    sentence_length = len(sentence.split())
                    if current_length + sentence_length > 150 and current_chunk:
                        refined_chunks.append(' '.join(current_chunk))
                        current_chunk = [sentence]
                        current_length = sentence_length
                    else:
                        current_chunk.append(sentence)
                        current_length += sentence_length

                if current_chunk:
                    refined_chunks.append(' '.join(current_chunk))
            else:
                refined_chunks.append(chunk)

        return refined_chunks

class HTMLParser(BaseParser):
    """HTML 解析器"""

    def can_handle(self, content_type: str) -> bool:
        return content_type in ['html', 'htm', 'text/html']

    def parse(self, content: str, metadata: Optional[Dict] = None) -> Dict[str, Any]:
        """解析 HTML 内容"""
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(content, 'html.parser')

            # 提取标题
            title = soup.title.string if soup.title else ""

            # 移除脚本和样式
            for script in soup(["script", "style"]):
                script.decompose()

            # 提取正文
            content_body = soup.get_text(separator='\n', strip=True)

            # 提取链接
            links = []
            for link in soup.find_all('a', href=True):
                links.append({
                    'text': link.get_text(strip=True),
                    'url': link['href']
                })

            # 提取图片
            images = []
            for img in soup.find_all('img', src=True):
                images.append({
                    'alt': img.get('alt', ''),
                    'src': img['src']
                })

            # 提取元数据
            meta_tags = {}
            for meta in soup.find_all('meta'):
                name = meta.get('name', meta.get('property', ''))
                content_value = meta.get('content', '')
                if name:
                    meta_tags[name] = content_value

            extracted_metadata = {
                'word_count': len(content_body.split()),
                'link_count': len(links),
                'image_count': len(images),
                'meta_tags': meta_tags,
                'has_article_structure': bool(soup.find('article')),
            }

            return {
                'title': title,
                'content': content_body,
                'metadata': {**extracted_metadata, **(metadata or {})},
                'chunks': self._create_chunks(content_body),
                'type': 'html',
                'links': links,
                'images': images
            }
        except ImportError:
            # 如果没有 BeautifulSoup，使用简单的正则解析
            return self._simple_html_parse(content, metadata)

    def _simple_html_parse(self, content: str, metadata: Optional[Dict]) -> Dict[str, Any]:
        """简单的 HTML 解析（无需外部依赖）"""
        # 提取标题
        title_match = re.search(r'<title[^>]*>(.*?)</title>', content, re.DOTALL | re.IGNORECASE)
        title = title_match.group(1).strip() if title_match else ""

        # 移除 HTML 标签
        content_body = re.sub(r'<[^>]+>', ' ', content)
        content_body = re.sub(r'\s+', ' ', content_body).strip()

        return {
            'title': title,
            'content': content_body,
            'metadata': metadata or {},
            'chunks': self._create_chunks(content_body),
            'type': 'html'
        }

    def _create_chunks(self, content: str) -> List[str]:
        """创建内容分块"""
        return TextParser._create_chunks(self, content)

class PDFParser(BaseParser):
    """PDF 解析器"""

    def can_handle(self, content_type: str) -> bool:
        return content_type in ['pdf', 'application/pdf']

    def parse(self, content: str, metadata: Optional[Dict] = None) -> Dict[str, Any]:
        """解析 PDF 内容"""
        # 这里应该使用实际的 PDF 解析库
        # 由于这是一个初始化项目，我们将提供一个接口
        raise NotImplementedError("PDF 解析需要安装额外的库，如 PyPDF2 或 pdfminer")

    def parse_with_pypdf2(self, file_path: str, metadata: Optional[Dict] = None) -> Dict[str, Any]:
        """使用 PyPDF2 解析 PDF"""
        try:
            import PyPDF2

            with open(file_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)

                title = reader.metadata.get('/Title', '')
                page_count = len(reader.pages)

                content_parts = []
                for page in reader.pages:
                    content_parts.append(page.extract_text())

                content_body = '\n\n'.join(content_parts)

                return {
                    'title': title,
                    'content': content_body,
                    'metadata': {
                        'page_count': page_count,
                        'word_count': len(content_body.split()),
                        **(metadata or {})
                    },
                    'chunks': self._create_chunks(content_body),
                    'type': 'pdf'
                }
        except ImportError:
            raise ImportError("请安装 PyPDF2: pip install PyPDF2")

class ConversationParser(BaseParser):
    """对话记录解析器"""

    def can_handle(self, content_type: str) -> bool:
        return content_type in ['conversation', 'chat', 'dialogue']

    def parse(self, content: str, metadata: Optional[Dict] = None) -> Dict[str, Any]:
        """解析对话记录"""

        # 尝试解析为 JSON 格式
        try:
            conversation_data = json.loads(content)
            return self._parse_json_conversation(conversation_data, metadata)
        except json.JSONDecodeError:
            # 如果不是 JSON，尝试解析为文本格式
            return self._parse_text_conversation(content, metadata)

    def _parse_json_conversation(self, data: Dict, metadata: Optional[Dict]) -> Dict[str, Any]:
        """解析 JSON 格式的对话"""

        messages = []
        participants = set()

        # 支持不同的 JSON 结构
        if 'messages' in data:
            # Discord/Slack 格式
            for msg in data['messages']:
                sender = msg.get('author', msg.get('user', {}).get('name', 'Unknown'))
                participants.add(sender)
                messages.append({
                    'sender': sender,
                    'content': msg.get('content', ''),
                    'timestamp': msg.get('timestamp', ''),
                    'type': 'message'
                })
        elif 'conversations' in data:
            # ChatGPT 格式
            for conv in data['conversations']:
                if 'message' in conv:
                    msg = conv['message']
                    sender = msg.get('author', {}).get('role', 'unknown')
                    participants.add(sender)
                    messages.append({
                        'sender': sender,
                        'content': msg.get('content', {}).get('parts', [''])[0],
                        'timestamp': msg.get('create_time', ''),
                        'type': 'message'
                    })
        else:
            # 其他格式
            messages = self._extract_messages_from_generic_json(data)

        # 构建内容
        content_lines = []
        for msg in messages:
            timestamp_str = f" [{msg['timestamp']}]" if msg.get('timestamp') else ""
            content_lines.append(f"{msg['sender']}{timestamp_str}: {msg['content']}")

        content_body = '\n'.join(content_lines)

        # 提取元数据
        extracted_metadata = {
            'message_count': len(messages),
            'participant_count': len(participants),
            'participants': list(participants),
            'conversation_type': self._detect_conversation_type(messages)
        }

        return {
            'title': f"对话记录 - {len(messages)} 条消息",
            'content': content_body,
            'metadata': {**extracted_metadata, **(metadata or {})},
            'chunks': self._create_chunks(content_body),
            'type': 'conversation',
            'raw_messages': messages
        }

    def _parse_text_conversation(self, content: str, metadata: Optional[Dict]) -> Dict[str, Any]:
        """解析文本格式的对话"""

        # 常见对话格式模式
        patterns = [
            # 格式: [时间] 用户名: 内容
            r'^\s*\[([^\]]+)\]\s*([^:]+):\s*(.+)$',
            # 格式: 用户名 [时间]: 内容
            r'^\s*([^[]+)\s*\[([^\]]+)\]:\s*(.+)$',
            # 格式: 用户名: 内容
            r'^\s*([^:]+):\s*(.+)$',
            # 格式: 时间 - 用户名 - 内容
            r'^\s*([^-\s][^-\n]+?)\s*-\s*([^-][^-\n]+?)\s*-\s*(.+)$'
        ]

        messages = []
        participants = set()

        lines = content.split('\n')
        current_message = None

        for line in lines:
            line = line.strip()
            if not line:
                continue

            matched = False
            for pattern in patterns:
                match = re.match(pattern, line)
                if match:
                    if len(match.groups()) == 3:
                        timestamp, sender, message = match.groups()
                    else:
                        sender, message = match.groups()
                        timestamp = None

                    if current_message and sender != current_message.get('sender'):
                        # 保存当前消息
                        messages.append(current_message)
                        current_message = None

                    participants.add(sender.strip())

                    if current_message is None:
                        current_message = {
                            'sender': sender.strip(),
                            'content': message.strip(),
                            'timestamp': timestamp.strip() if timestamp else None
                        }
                    else:
                        # 续写当前消息
                        current_message['content'] += '\n' + line

                    matched = True
                    break

            if not matched and current_message:
                # 续写当前消息
                current_message['content'] += '\n' + line

        if current_message:
            messages.append(current_message)

        # 构建内容
        content_lines = []
        for msg in messages:
            timestamp_str = f" [{msg['timestamp']}]" if msg.get('timestamp') else ""
            content_lines.append(f"{msg['sender']}{timestamp_str}: {msg['content']}")

        content_body = '\n'.join(content_lines)

        extracted_metadata = {
            'message_count': len(messages),
            'participant_count': len(participants),
            'participants': list(participants),
            'conversation_type': 'unknown'
        }

        return {
            'title': f"对话记录 - {len(messages)} 条消息",
            'content': content_body,
            'metadata': {**extracted_metadata, **(metadata or {})},
            'chunks': self._create_chunks(content_body),
            'type': 'conversation',
            'raw_messages': messages
        }

    def _extract_messages_from_generic_json(self, data: Any) -> List[Dict]:
        """从通用 JSON 结构中提取消息"""
        messages = []

        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    if 'text' in item:
                        messages.append({
                            'sender': item.get('speaker', item.get('role', 'unknown')),
                            'content': item['text'],
                            'timestamp': item.get('time', item.get('timestamp'))
                        })
        elif isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, str) and len(value) > 10:
                    messages.append({
                        'sender': key,
                        'content': value,
                        'timestamp': None
                    })

        return messages

    def _detect_conversation_type(self, messages: List[Dict]) -> str:
        """检测对话类型"""
        if not messages:
            return 'unknown'

        # 检查是否是客服对话
        customer_service_keywords = ['客服', 'support', 'help', '服务', 'customer']
        senders = [msg.get('sender', '').lower() for msg in messages]

        if any(any(keyword in sender for keyword in customer_service_keywords) for sender in senders):
            return 'customer_service'

        # 检查是否是技术讨论
        tech_keywords = ['code', 'bug', 'error', 'issue', 'technical', 'dev', 'engineer']
        contents = ' '.join(msg.get('content', '').lower() for msg in messages)

        if any(keyword in contents for keyword in tech_keywords):
            return 'technical_discussion'

        # 检查是否是团队会议
        meeting_keywords = ['meeting', '会议', '讨论', 'review', 'agenda']
        if any(keyword in contents for keyword in meeting_keywords):
            return 'meeting'

        return 'general_conversation'

    def _create_chunks(self, content: str) -> List[str]:
        """为对话创建分块"""
        # 按消息创建分块
        lines = content.split('\n')
        chunks = []
        current_chunk = []
        current_sender = None

        for line in lines:
            if ':' in line and not line.strip().startswith(' '):
                # 新消息开始
                if current_chunk and len(current_chunk) > 0:
                    chunks.append('\n'.join(current_chunk))

                # 检查发送者是否变化
                sender_part = line.split(':', 1)[0]
                if current_sender and sender_part.strip() != current_sender:
                    # 发送者变化，开始新分块
                    if current_chunk:
                        chunks.append('\n'.join(current_chunk))
                        current_chunk = []

                current_sender = sender_part.strip()
                current_chunk.append(line)
            else:
                # 续写消息
                current_chunk.append(line)

        if current_chunk:
            chunks.append('\n'.join(current_chunk))

        return chunks

class MarkdownParser(BaseParser):
    """Markdown 解析器"""

    def can_handle(self, content_type: str) -> bool:
        return content_type in ['markdown', 'md', 'mdown']

    def parse(self, content: str, metadata: Optional[Dict] = None) -> Dict[str, Any]:
        """解析 Markdown 内容"""

        # 提取标题
        title_match = re.search(r'^#+\s+(.+)$', content, re.MULTILINE)
        title = title_match.group(1).strip() if title_match else ""

        # 提取链接
        links = re.findall(r'\[([^\]]+)\]\(([^\)]+)\)', content)

        # 提取图片
        images = re.findall(r'!\[([^\]]*)\]\(([^\)]+)\)', content)

        # 提取代码块
        code_blocks = re.findall(r'```(\w+)?\n(.*?)```', content, re.DOTALL)

        # 提取列表项
        list_items = re.findall(r'^\s*[-*+]\s+(.+)$', content, re.MULTILINE)

        # 提取表格
        tables = re.findall(r'^\|.*\|$', content, re.MULTILINE)

        # 转换为纯文本
        content_body = self._markdown_to_text(content)

        extracted_metadata = {
            'link_count': len(links),
            'image_count': len(images),
            'code_block_count': len(code_blocks),
            'list_item_count': len(list_items),
            'table_count': len(tables),
            'heading_levels': self._extract_heading_levels(content),
            'word_count': len(content_body.split())
        }

        return {
            'title': title,
            'content': content_body,
            'metadata': {**extracted_metadata, **(metadata or {})},
            'chunks': self._create_chunks(content),
            'type': 'markdown',
            'links': [{'text': text, 'url': url} for text, url in links],
            'images': [{'alt': alt, 'src': src} for alt, src in images],
            'code_blocks': [{'language': lang or 'unknown', 'code': code.strip()}
                           for lang, code in code_blocks]
        }

    def _markdown_to_text(self, content: str) -> str:
        """将 Markdown 转换为纯文本"""
        # 移除代码块
        content = re.sub(r'```.*?```', ' ', content, flags=re.DOTALL)

        # 移除行内代码
        content = re.sub(r'`([^`]+)`', r'\1', content)

        # 移除链接，保留文本
        content = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', content)

        # 移除图片，保留 alt 文本
        content = re.sub(r'!\[([^\]]*)\]\([^\)]+\)', r'\1', content)

        # 移除格式标记
        content = re.sub(r'\*\*([^*]+)\*\*', r'\1', content)
        content = re.sub(r'\*([^*]+)\*', r'\1', content)
        content = re.sub(r'__([^_]+)__', r'\1', content)
        content = re.sub(r'_([^_]+)_', r'\1', content)

        # 移除标题标记
        content = re.sub(r'^#+\s+', '', content, flags=re.MULTILINE)

        # 移除列表标记
        content = re.sub(r'^\s*[-*+]\s+', '', content, flags=re.MULTILINE)
        content = re.sub(r'^\s*\d+\.\s+', '', content, flags=re.MULTILINE)

        # 移除表格
        content = re.sub(r'^\|.*\|$', '', content, flags=re.MULTILINE)

        # 压缩空白
        content = re.sub(r'\s+', ' ', content)

        return content.strip()

    def _extract_heading_levels(self, content: str) -> Dict[str, int]:
        """提取标题级别统计"""
        headings = re.findall(r'^(#+)\s+(.+)$', content, re.MULTILINE)
        levels = {}

        for hashes, _ in headings:
            level = len(hashes)
            levels[f'h{level}'] = levels.get(f'h{level}', 0) + 1

        return levels

    def _create_chunks(self, content: str) -> List[str]:
        """为 Markdown 创建分块"""
        # 按标题分块
        chunks = []
        sections = re.split(r'^(#+)\s+(.+)$', content, flags=re.MULTILINE)

        current_chunk = []
        for i, section in enumerate(sections):
            if i % 3 == 0:
                # 内容部分
                if section.strip():
                    current_chunk.append(section.strip())
            else:
                # 标题部分
                if current_chunk:
                    chunks.append('\n'.join(current_chunk))
                    current_chunk = []

        if current_chunk:
            chunks.append('\n'.join(current_chunk))

        # 如果没有标题结构，按段落分块
        if not chunks:
            chunks = TextParser._create_chunks(self, content)

        return chunks

class ParserFactory:
    """解析器工厂"""

    def __init__(self):
        self.parsers = [
            TextParser(),
            HTMLParser(),
            PDFParser(),
            ConversationParser(),
            MarkdownParser()
        ]

    def get_parser(self, content_type: str) -> Optional[BaseParser]:
        """获取适合的解析器"""
        for parser in self.parsers:
            if parser.can_handle(content_type):
                return parser
        return None

    def parse_content(self, content: str, content_type: str,
                     metadata: Optional[Dict] = None) -> Optional[Dict[str, Any]]:
        """解析内容"""
        parser = self.get_parser(content_type)
        if parser:
            return parser.parse(content, metadata)
        return None

    def detect_content_type(self, content: str, file_path: Optional[str] = None) -> str:
        """自动检测内容类型"""

        # 根据文件路径检测
        if file_path:
            ext = file_path.split('.')[-1].lower()
            if ext in ['txt', 'text']:
                return 'text'
            elif ext in ['html', 'htm']:
                return 'html'
            elif ext == 'pdf':
                return 'pdf'
            elif ext in ['md', 'markdown', 'mdown']:
                return 'markdown'
            elif ext in ['json']:
                # 检查是否为对话格式
                try:
                    data = json.loads(content)
                    if 'messages' in data or 'conversations' in data:
                        return 'conversation'
                except:
                    pass
                return 'text'

        # 根据内容检测
        content = content.strip()

        # 检查 HTML
        if content.startswith('<!DOCTYPE') or content.startswith('<html'):
            return 'html'

        # 检查 JSON
        if content.startswith('{') or content.startswith('['):
            try:
                data = json.loads(content)
                if 'messages' in data or 'conversations' in data:
                    return 'conversation'
                return 'text'
            except:
                pass

        # 检查 Markdown
        if re.search(r'^(#+|\*|\-|\+|`)', content, re.MULTILINE):
            return 'markdown'

        # 检查对话格式
        if re.search(r'^\s*[^:\n]+:\s*.+$', content, re.MULTILINE):
            lines = content.split('\n')[:10]
            dialogue_lines = sum(1 for line in lines if ':' in line and not line.strip().startswith(' '))
            if dialogue_lines >= 3:
                return 'conversation'

        # 默认文本
        return 'text'