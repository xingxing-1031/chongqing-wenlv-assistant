"""
对话记忆管理 (ChatMemory) - v2.1
==================================
解决多轮对话记忆问题，前端只需传 session_id，后端自动管理对话历史。

功能：
  - session_id 管理会话
  - 自动存储和检索对话历史
  - 自动清理过期会话
  - 最大轮数控制

使用方式（前端视角）：
  第一轮: POST /api/chat/session {"session_id": "", "question": "洪崖洞在哪"}
          → 后端分配 session_id "abc123"，自动记录历史
  第二轮: POST /api/chat/session {"session_id": "abc123", "question": "几点关门"}
          → 后端自动带上历史记录，回答后自动追加
"""

import time
import uuid
from typing import List, Dict, Optional


class ChatMemory:
    """
    对话记忆管理器

    原理：
      用字典存储会话：{session_id: {history: [...], last_access: timestamp}}
      每个session独立，互不干扰。
    """

    def __init__(self, max_rounds: int = 5, session_ttl: int = 3600):
        """
        Args:
            max_rounds: 最多保留几轮对话（一轮=user问+assistant答）
            session_ttl: 会话过期时间（秒），默认1小时
        """
        self.max_rounds = max_rounds
        self.session_ttl = session_ttl
        # 存储结构：{session_id: {"history": [...], "last_access": timestamp}}
        self._sessions: Dict[str, dict] = {}

    # ========== 公共接口 ==========

    def create_session(self) -> str:
        """创建新会话，返回 session_id"""
        session_id = str(uuid.uuid4())[:8]  # 取前8位，简洁如 "a1b2c3d4"
        self._sessions[session_id] = {
            "history": [],
            "last_access": time.time(),
        }
        print(f"  [ChatMemory] 创建新会话: {session_id}")
        return session_id

    def get_or_create_session(self, session_id: Optional[str] = None) -> str:
        """
        获取已有session，或创建新的
        参数为空/不存在 → 自动创建
        """
        if session_id and session_id in self._sessions:
            self._sessions[session_id]["last_access"] = time.time()
            return session_id
        return self.create_session()

    def get_history(self, session_id: str) -> List[Dict]:
        """获取指定会话的历史记录（用于传给大模型）"""
        session = self._sessions.get(session_id)
        if not session:
            return []
        session["last_access"] = time.time()  # 刷新访问时间
        return session["history"]

    def add_turn(self, session_id: str, user_message: str, assistant_message: str):
        """
        添加一轮对话到历史记录

        自动管理最大轮数，超出则丢弃最早的内容。
        """
        session = self._sessions.get(session_id)
        if not session:
            return

        # 追加本轮问答
        session["history"].append({"role": "user", "content": user_message})
        session["history"].append({"role": "assistant", "content": assistant_message})
        session["last_access"] = time.time()

        # 限制最大轮数：保留最后 max_rounds*2 条消息
        max_messages = self.max_rounds * 2
        if len(session["history"]) > max_messages:
            session["history"] = session["history"][-max_messages:]

        print(f"  [ChatMemory] 会话 {session_id}: 已记录，共 {len(session['history'])//2} 轮")

    def clear_session(self, session_id: str):
        """清除指定会话"""
        if session_id in self._sessions:
            del self._sessions[session_id]
            print(f"  [ChatMemory] 清除会话: {session_id}")

    def cleanup_expired(self):
        """
        清理过期会话（可周期性调用）
        返回清理的数量
        """
        now = time.time()
        expired = [
            sid for sid, session in self._sessions.items()
            if now - session["last_access"] > self.session_ttl
        ]
        for sid in expired:
            del self._sessions[sid]
        if expired:
            print(f"  [ChatMemory] 清理了 {len(expired)} 个过期会话")
        return len(expired)

    @property
    def active_sessions(self) -> int:
        """当前活跃会话数"""
        return len(self._sessions)


# ============================================================
# 全局单例模式（整个后端共用一个ChatMemory实例）
# ============================================================
_default_memory: Optional[ChatMemory] = None


def get_chat_memory(max_rounds: int = 5, session_ttl: int = 3600) -> ChatMemory:
    """获取/创建全局对话记忆实例"""
    global _default_memory
    if _default_memory is None:
        _default_memory = ChatMemory(max_rounds=max_rounds, session_ttl=session_ttl)
    return _default_memory
