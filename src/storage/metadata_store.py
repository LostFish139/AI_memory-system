# 元数据管理模块
"""
SQLite 元数据存储管理器
管理文档元数据、时间索引、标签等信息
"""

import sqlite3
import json
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass, asdict
import os
from contextlib import contextmanager

@dataclass
class MetadataRecord:
    """元数据记录数据类"""
    id: str
    content_id: str
    content_type: str
    title: str
    created_at: datetime
    updated_at: Optional[datetime] = None
    source: Optional[str] = None
    tags: Optional[List[str]] = None
    source_url: Optional[str] = None
    author: Optional[str] = None
    word_count: Optional[int] = None
    chunk_count: Optional[int] = None
    parent_id: Optional[str] = None
    version: int = 1
    custom_metadata: Optional[Dict[str, Any]] = None

class MetadataStore:
    """元数据存储管理器"""

    def __init__(self, db_path: str = "./data/metadata.db"):
        """
        初始化元数据存储

        Args:
            db_path: 数据库文件路径
        """
        self.db_path = db_path

        # 确保目录存在
        os.makedirs(os.path.dirname(db_path), exist_ok=True)

        # 初始化数据库
        self._init_database()

    @contextmanager
    def _get_connection(self):
        """获取数据库连接"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_database(self):
        """初始化数据库表结构"""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # 创建元数据表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS metadata (
                    id TEXT PRIMARY KEY,
                    content_id TEXT UNIQUE NOT NULL,
                    content_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TIMESTAMP NOT NULL,
                    updated_at TIMESTAMP,
                    source TEXT,
                    tags TEXT,
                    source_url TEXT,
                    author TEXT,
                    word_count INTEGER,
                    chunk_count INTEGER,
                    parent_id TEXT,
                    version INTEGER DEFAULT 1,
                    custom_metadata TEXT,
                    fulltext_content TEXT
                )
            ''')

            # 创建标签索引
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_tags ON metadata(tags)
            ''')

            # 创建时间索引
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_created_at ON metadata(created_at)
            ''')

            # 创建内容类型索引
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_content_type ON metadata(content_type)
            ''')

            # 创建来源索引
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_source ON metadata(source)
            ''')

            # 创建全文搜索虚拟表（如果支持）
            try:
                cursor.execute('''
                    CREATE VIRTUAL TABLE IF NOT EXISTS metadata_fts USING fts5(
                        title, fulltext_content, tags, source
                    )
                ''')
            except sqlite3.OperationalError:
                # 如果不支持 FTS5，忽略
                pass

            conn.commit()

    def add(self, record: MetadataRecord) -> bool:
        """
        添加元数据记录

        Args:
            record: 元数据记录

        Returns:
            是否成功
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                # 序列化复杂字段
                tags_json = json.dumps(record.tags or [])
                custom_metadata_json = json.dumps(record.custom_metadata or {})

                # 获取当前时间
                now = datetime.now()
                if not record.created_at:
                    record.created_at = now
                record.updated_at = now

                # 插入记录
                cursor.execute('''
                    INSERT INTO metadata (
                        id, content_id, content_type, title, created_at, updated_at,
                        source, tags, source_url, author, word_count, chunk_count,
                        parent_id, version, custom_metadata, fulltext_content
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    record.id,
                    record.content_id,
                    record.content_type,
                    record.title,
                    record.created_at,
                    record.updated_at,
                    record.source,
                    tags_json,
                    record.source_url,
                    record.author,
                    record.word_count,
                    record.chunk_count,
                    record.parent_id,
                    record.version,
                    custom_metadata_json,
                    record.custom_metadata.get('fulltext_content') if record.custom_metadata else None
                ))

                # 更新全文搜索索引
                try:
                    cursor.execute('''
                        INSERT INTO metadata_fts (
                            rowid, title, fulltext_content, tags, source
                        ) VALUES (?, ?, ?, ?, ?)
                    ''', (
                        cursor.lastrowid,
                        record.title,
                        record.custom_metadata.get('fulltext_content') if record.custom_metadata else None,
                        ' '.join(record.tags or []),
                        record.source or ''
                    ))
                except:
                    pass

                conn.commit()
                return True
        except sqlite3.Error:
            return False

    def batch_add(self, records: List[MetadataRecord]) -> int:
        """
        批量添加元数据记录

        Args:
            records: 元数据记录列表

        Returns:
            成功添加的数量
        """
        success_count = 0
        for record in records:
            if self.add(record):
                success_count += 1
        return success_count

    def get(self, content_id: str) -> Optional[MetadataRecord]:
        """
        获取元数据记录

        Args:
            content_id: 内容ID

        Returns:
            元数据记录
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                cursor.execute('''
                    SELECT * FROM metadata WHERE content_id = ?
                ''', (content_id,))

                row = cursor.fetchone()
                if row:
                    return self._row_to_record(row)
                return None
        except sqlite3.Error:
            return None

    def get_by_ids(self, ids: List[str]) -> List[MetadataRecord]:
        """
        根据ID列表获取元数据记录

        Args:
            ids: ID列表

        Returns:
            元数据记录列表
        """
        if not ids:
            return []

        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                placeholders = ','.join(['?' for _ in ids])
                cursor.execute(f'''
                    SELECT * FROM metadata WHERE id IN ({placeholders})
                ''', ids)

                rows = cursor.fetchall()
                return [self._row_to_record(row) for row in rows]
        except sqlite3.Error:
            return []

    def update(self, record: MetadataRecord) -> bool:
        """
        更新元数据记录

        Args:
            record: 元数据记录

        Returns:
            是否成功
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                # 序列化复杂字段
                tags_json = json.dumps(record.tags or [])
                custom_metadata_json = json.dumps(record.custom_metadata or {})

                # 更新时间
                record.updated_at = datetime.now()

                cursor.execute('''
                    UPDATE metadata SET
                        title = ?,
                        updated_at = ?,
                        source = ?,
                        tags = ?,
                        source_url = ?,
                        author = ?,
                        word_count = ?,
                        chunk_count = ?,
                        parent_id = ?,
                        version = ?,
                        custom_metadata = ?,
                        fulltext_content = ?
                    WHERE content_id = ?
                ''', (
                    record.title,
                    record.updated_at,
                    record.source,
                    tags_json,
                    record.source_url,
                    record.author,
                    record.word_count,
                    record.chunk_count,
                    record.parent_id,
                    record.version + 1,
                    custom_metadata_json,
                    record.custom_metadata.get('fulltext_content') if record.custom_metadata else None,
                    record.content_id
                ))

                # 更新全文搜索索引
                try:
                    cursor.execute('''
                        UPDATE metadata_fts SET
                            title = ?,
                            fulltext_content = ?,
                            tags = ?,
                            source = ?
                        WHERE rowid = (
                            SELECT rowid FROM metadata WHERE content_id = ?
                        )
                    ''', (
                        record.title,
                        record.custom_metadata.get('fulltext_content') if record.custom_metadata else None,
                        ' '.join(record.tags or []),
                        record.source or '',
                        record.content_id
                    ))
                except:
                    pass

                conn.commit()
                return cursor.rowcount > 0
        except sqlite3.Error:
            return False

    def delete(self, content_id: str) -> bool:
        """
        删除元数据记录

        Args:
            content_id: 内容ID

        Returns:
            是否成功
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                # 获取rowid用于删除FTS记录
                cursor.execute('''
                    SELECT rowid FROM metadata WHERE content_id = ?
                ''', (content_id,))

                row = cursor.fetchone()
                rowid = row[0] if row else None

                # 删除主记录
                cursor.execute('''
                    DELETE FROM metadata WHERE content_id = ?
                ''', (content_id,))

                # 删除FTS记录
                if rowid:
                    try:
                        cursor.execute('''
                            DELETE FROM metadata_fts WHERE rowid = ?
                        ''', (rowid,))
                    except:
                        pass

                conn.commit()
                return cursor.rowcount > 0
        except sqlite3.Error:
            return False

    def search_by_tags(self, tags: List[str], operator: str = "AND") -> List[MetadataRecord]:
        """
        根据标签搜索

        Args:
            tags: 标签列表
            operator: 操作符 (AND, OR)

        Returns:
            元数据记录列表
        """
        if not tags:
            return []

        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                if operator.upper() == "AND":
                    # 所有标签都匹配
                    placeholders = ' AND '.join(['json_extract(tags, "$") LIKE ?' for _ in tags])
                    query = f'''
                        SELECT * FROM metadata WHERE {placeholders}
                        ORDER BY created_at DESC
                    '''
                    params = [f'%{tag}%' for tag in tags]
                else:
                    # 任意标签匹配
                    placeholders = ' OR '.join(['json_extract(tags, "$") LIKE ?' for _ in tags])
                    query = f'''
                        SELECT * FROM metadata WHERE {placeholders}
                        ORDER BY created_at DESC
                    '''
                    params = [f'%{tag}%' for tag in tags]

                cursor.execute(query, params)
                rows = cursor.fetchall()
                return [self._row_to_record(row) for row in rows]
        except sqlite3.Error:
            return []

    def search_by_time_range(self,
                           start_date: datetime,
                           end_date: datetime,
                           content_type: Optional[str] = None) -> List[MetadataRecord]:
        """
        根据时间范围搜索

        Args:
            start_date: 开始日期
            end_date: 结束日期
            content_type: 内容类型过滤

        Returns:
            元数据记录列表
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                if content_type:
                    cursor.execute('''
                        SELECT * FROM metadata
                        WHERE created_at BETWEEN ? AND ?
                        AND content_type = ?
                        ORDER BY created_at DESC
                    ''', (start_date, end_date, content_type))
                else:
                    cursor.execute('''
                        SELECT * FROM metadata
                        WHERE created_at BETWEEN ? AND ?
                        ORDER BY created_at DESC
                    ''', (start_date, end_date))

                rows = cursor.fetchall()
                return [self._row_to_record(row) for row in rows]
        except sqlite3.Error:
            return []

    def search_by_content_type(self, content_type: str) -> List[MetadataRecord]:
        """
        根据内容类型搜索

        Args:
            content_type: 内容类型

        Returns:
            元数据记录列表
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                cursor.execute('''
                    SELECT * FROM metadata
                    WHERE content_type = ?
                    ORDER BY created_at DESC
                ''', (content_type,))

                rows = cursor.fetchall()
                return [self._row_to_record(row) for row in rows]
        except sqlite3.Error:
            return []

    def fulltext_search(self, query: str, limit: int = 20) -> List[MetadataRecord]:
        """
        全文搜索

        Args:
            query: 搜索查询
            limit: 返回数量限制

        Returns:
            元数据记录列表
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                # 使用FTS进行搜索
                try:
                    cursor.execute('''
                        SELECT m.* FROM metadata m
                        JOIN metadata_fts fts ON m.rowid = fts.rowid
                        WHERE metadata_fts MATCH ?
                        ORDER BY rank
                        LIMIT ?
                    ''', (query, limit))

                    rows = cursor.fetchall()
                    return [self._row_to_record(row) for row in rows]
                except sqlite3.OperationalError:
                    # 如果不支持FTS，使用LIKE进行简单搜索
                    cursor.execute('''
                        SELECT * FROM metadata
                        WHERE title LIKE ? OR fulltext_content LIKE ?
                        ORDER BY created_at DESC
                        LIMIT ?
                    ''', (f'%{query}%', f'%{query}%', limit))

                    rows = cursor.fetchall()
                    return [self._row_to_record(row) for row in rows]
        except sqlite3.Error:
            return []

    def get_stats(self) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            统计信息字典
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                # 获取总记录数
                cursor.execute('SELECT COUNT(*) as count FROM metadata')
                total_count = cursor.fetchone()['count']

                # 获取内容类型分布
                cursor.execute('''
                    SELECT content_type, COUNT(*) as count
                    FROM metadata
                    GROUP BY content_type
                ''')
                type_distribution = dict(cursor.fetchall())

                # 获取标签统计
                cursor.execute('''
                    SELECT tags, COUNT(*) as count
                    FROM metadata
                    WHERE tags IS NOT NULL AND tags != '[]'
                    GROUP BY tags
                ''')
                tag_stats = cursor.fetchall()

                # 获取时间范围
                cursor.execute('''
                    SELECT MIN(created_at) as min_date, MAX(created_at) as max_date
                    FROM metadata
                ''')
                date_range = cursor.fetchone()

                # 获取总词数
                cursor.execute('''
                    SELECT SUM(word_count) as total_words
                    FROM metadata
                    WHERE word_count IS NOT NULL
                ''')
                total_words = cursor.fetchone()['total_words'] or 0

                return {
                    'total_records': total_count,
                    'content_type_distribution': type_distribution,
                    'tag_stats': tag_stats,
                    'date_range': {
                        'earliest': date_range['min_date'],
                        'latest': date_range['max_date']
                    },
                    'total_words': total_words,
                    'average_words_per_record': total_words / total_count if total_count > 0 else 0
                }
        except sqlite3.Error as e:
            return {'error': str(e)}

    def _row_to_record(self, row: sqlite3.Row) -> MetadataRecord:
        """将数据库行转换为元数据记录"""
        return MetadataRecord(
            id=row['id'],
            content_id=row['content_id'],
            content_type=row['content_type'],
            title=row['title'],
            created_at=datetime.fromisoformat(row['created_at']) if row['created_at'] else datetime.now(),
            updated_at=datetime.fromisoformat(row['updated_at']) if row['updated_at'] else None,
            source=row['source'],
            tags=json.loads(row['tags']) if row['tags'] else [],
            source_url=row['source_url'],
            author=row['author'],
            word_count=row['word_count'],
            chunk_count=row['chunk_count'],
            parent_id=row['parent_id'],
            version=row['version'],
            custom_metadata=json.loads(row['custom_metadata']) if row['custom_metadata'] else {}
        )

    def backup(self, backup_path: str) -> bool:
        """
        备份数据库

        Args:
            backup_path: 备份路径

        Returns:
            是否成功
        """
        try:
            import shutil

            if os.path.exists(self.db_path):
                shutil.copy2(self.db_path, backup_path)
                return True
            return False
        except Exception:
            return False

    def restore(self, backup_path: str) -> bool:
        """
        从备份恢复数据库

        Args:
            backup_path: 备份路径

        Returns:
            是否成功
        """
        try:
            import shutil

            if os.path.exists(backup_path):
                shutil.copy2(backup_path, self.db_path)
                # 重新初始化数据库
                self._init_database()
                return True
            return False
        except Exception:
            return False


class MetadataStoreFactory:
    """元数据存储工厂"""

    @staticmethod
    def create_metadata_store(
        store_type: str = "sqlite",
        db_path: str = "./data/metadata.db"
    ) -> Optional[MetadataStore]:
        """
        创建元数据存储

        Args:
            store_type: 存储类型 (sqlite, postgresql, mongodb)
            db_path: 数据库路径

        Returns:
            元数据存储实例
        """
        if store_type.lower() == "sqlite":
            return MetadataStore(db_path=db_path)
        elif store_type.lower() == "postgresql":
            # PostgreSQL 实现（需要安装 psycopg2）
            try:
                from .postgresql_metadata_store import PostgresMetadataStore
                return PostgresMetadataStore(db_path=db_path)
            except ImportError:
                raise ImportError("PostgreSQL 支持需要安装 psycopg2: pip install psycopg2-binary")
        elif store_type.lower() == "mongodb":
            # MongoDB 实现（需要安装 pymongo）
            try:
                from .mongodb_metadata_store import MongoDBMetadataStore
                return MongoDBMetadataStore(db_path=db_path)
            except ImportError:
                raise ImportError("MongoDB 支持需要安装 pymongo: pip install pymongo")
        else:
            raise ValueError(f"不支持的存储类型: {store_type}")