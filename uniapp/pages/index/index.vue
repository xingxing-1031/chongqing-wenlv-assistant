<template>
  <view class="chat-container">
    <!-- 顶部标题栏 -->
    <view class="header">
      <view class="header-title">重庆文旅助手</view>
      <view class="header-right">
        <text v-if="historyRounds > 0" class="header-rounds">{{ historyRounds }}轮</text>
        <view class="header-action" @tap="clearChat">
          <text>清空对话</text>
        </view>
      </view>
    </view>

    <!-- 快捷提问 -->
    <view class="quick-questions" v-if="messages.length === 0 && !loading">
      <text class="quick-label">试试这些问题：</text>
      <view class="quick-list">
        <view
          v-for="(q, i) in quickQuestions"
          :key="i"
          class="quick-chip"
          @tap="sendQuickQuestion(q)"
        >
          <text>{{ q }}</text>
        </view>
      </view>
    </view>

    <!-- 消息列表 -->
    <scroll-view
      class="messages"
      :scroll-y="true"
      :scroll-into-view="scrollToView"
      :style="{ height: scrollHeight + 'px' }"
      scroll-with-animation
    >
      <!-- 欢迎消息 -->
      <view v-if="messages.length === 0 && !loading" class="welcome-msg">
        <view class="welcome-avatar">
          <text class="welcome-avatar-text">渝</text>
        </view>
        <text class="welcome-title">你好，我是小渝！</text>
        <text class="welcome-desc">你的重庆文旅智能助手，景点、美食、交通、天气随时问我~</text>
      </view>

      <!-- 消息气泡 -->
      <view
        v-for="(msg, i) in messages"
        :key="i"
        :id="'msg-' + i"
        :class="msg.role === 'user' ? 'msg-row user-row' : 'msg-row ai-row'"
      >
        <view :class="msg.role === 'user' ? 'avatar user-avatar' : 'avatar ai-avatar'">
          <text class="avatar-text">{{ msg.role === 'user' ? '我' : '渝' }}</text>
        </view>
        <view :class="msg.role === 'user' ? 'bubble user-bubble' : 'bubble ai-bubble'">
          <!-- 意图 & RAG 状态标签 -->
          <view v-if="msg.role === 'assistant' && msg.intentLabel" class="msg-meta">
            <text class="meta-tag meta-intent">{{ msg.intentLabel }}</text>
            <text v-if="msg.usedRag" class="meta-tag meta-rag">知识库</text>
            <text v-else class="meta-tag meta-rag meta-no-rag">自主回答</text>
          </view>

          <text class="bubble-text" selectable="true">{{ msg.content }}</text>

          <!-- 参考资料 -->
          <view v-if="msg.sources && msg.sources.length" class="sources" @tap="msg.showSources = !msg.showSources">
            <view class="sources-header">
              <text class="sources-label">参考资料 ({{ msg.sources.length }})</text>
              <text class="sources-toggle">{{ msg.showSources ? '收起' : '展开' }}</text>
            </view>
            <view v-if="msg.showSources">
              <view
                v-for="(src, j) in msg.sources"
                :key="j"
                class="source-item"
              >
                <text class="source-name">{{ formatSourceName(src.source) }}</text>
                <text class="source-score" v-if="src.score">
                  相关度 {{ ((src.score || 0) / 10).toFixed(0) }}
                </text>
                <text class="source-text">{{ src.content }}</text>
              </view>
            </view>
          </view>
        </view>
      </view>

      <!-- 加载动画 -->
      <view v-if="loading" class="msg-row ai-row" id="loading">
        <view class="avatar ai-avatar">
          <text class="avatar-text">渝</text>
        </view>
        <view class="bubble ai-bubble loading-bubble">
          <view class="dot-inner"></view>
          <view class="dot-inner"></view>
          <view class="dot-inner"></view>
          <text class="loading-text">{{ loadingText }}</text>
        </view>
      </view>
    </scroll-view>

    <!-- 底部输入栏 -->
    <view class="input-bar">
      <view class="input-wrap">
        <input
          v-model="inputText"
          class="input"
          placeholder="想问什么？景点/美食/交通/天气..."
          :disabled="loading"
          confirm-type="send"
          @confirm="sendMessage"
        />
      </view>
      <view
        class="send-btn"
        :class="{ 'send-btn-active': inputText.trim() && !loading }"
        @tap="sendMessage"
      >
        <text class="send-btn-text">发送</text>
      </view>
    </view>
  </view>
</template>

<script>
import { sendMessageToSession, clearSession } from '@/api/rag.js'

const INTENT_LABELS = {
  attraction: '景点咨询',
  food: '美食推荐',
  transport: '交通出行',
  weather: '天气查询',
  other: '其他'
}

export default {
  data() {
    return {
      inputText: '',
      messages: [],
      loading: false,
      loadingText: '思考中',
      scrollToView: '',
      scrollHeight: 0,
      sessionId: '',
      historyRounds: 0,
      quickQuestions: [
        '洪崖洞几点关灯',
        '解放碑附近有什么好吃的',
        '长江索道票价多少钱',
        '推荐一家重庆火锅',
        '今天重庆天气怎么样'
      ]
    }
  },
  onLoad() {
    const sysInfo = uni.getSystemInfoSync()
    this.scrollHeight = sysInfo.windowHeight - 100

    // 动态调整快捷提问区域高度
    if (sysInfo.windowWidth < 375) {
      this.quickQuestions = this.quickQuestions.slice(0, 4)
    }
  },
  methods: {
    formatSourceName(path) {
      if (!path) return '知识库'
      const fileName = path.split('\\').pop() || path.split('/').pop() || ''
      return fileName.replace(/^\d+-/, '').replace(/\.md$/, '')
    },

    sendQuickQuestion(q) {
      this.inputText = q
      this.sendMessage()
    },

    async sendMessage() {
      const text = this.inputText.trim()
      if (!text || this.loading) return

      // 添加用户消息
      this.messages.push({ role: 'user', content: text })
      this.inputText = ''
      this.loading = true
      this.loadingText = '思考中'
      this.$nextTick(() => {
        this.scrollToView = 'loading'
      })

      // 模拟多种加载文案
      const loadingTexts = ['查询知识库中', '整理信息中', '组织回答中']
      let loadIdx = 0
      const loadTimer = setInterval(() => {
        this.loadingText = loadingTexts[loadIdx % loadingTexts.length]
        loadIdx++
      }, 1800)

      try {
        const res = await sendMessageToSession(this.sessionId, text)

        // 保存 session_id
        if (res.session_id) {
          this.sessionId = res.session_id
        }
        this.historyRounds = res.history_rounds || 1

        // 构建助手消息
        const answer = res.answer || '抱歉，我没能理解您的问题'
        const intentLabel = INTENT_LABELS[res.intent] || res.intent_label || ''
        const sources = (res.sources || []).map(s => ({
          content: s.content || '',
          source: s.source || '知识库',
          score: s.score || 0
        }))

        this.messages.push({
          role: 'assistant',
          content: answer,
          intentLabel: intentLabel,
          usedRag: res.used_rag !== undefined ? res.used_rag : true,
          sources: sources,
          showSources: false
        })

        // 类型机效果：延迟后逐字显示（简化版）
        const msgIdx = this.messages.length - 1
        const fullContent = answer
        if (fullContent.length > 30) {
          // 快速显示前半部分
          this.messages[msgIdx].content = fullContent.slice(0, Math.floor(fullContent.length / 2))
          await this.$nextTick()
          // 逐段追加
          let pos = Math.floor(fullContent.length / 2)
          const typeTimer = setInterval(() => {
            if (pos >= fullContent.length) {
              clearInterval(typeTimer)
              this.messages[msgIdx].content = fullContent
              return
            }
            const chunk = Math.min(3, fullContent.length - pos)
            pos += chunk
            this.messages[msgIdx].content = fullContent.slice(0, pos)
          }, 20)
        }
      } catch (err) {
        this.messages.push({
          role: 'assistant',
          content: '网络错误：' + (err.message || '请检查后端服务是否启动'),
          intentLabel: '',
          usedRag: false,
          sources: [],
          showSources: false
        })
      } finally {
        clearInterval(loadTimer)
        this.loading = false
        this.loadingText = '思考中'
        this.$nextTick(() => {
          const lastIdx = this.messages.length - 1
          this.scrollToView = 'msg-' + lastIdx
        })
      }
    },

    async clearChat() {
      uni.showModal({
        title: '提示',
        content: '确定要清空对话并开始新会话吗？',
        success: async (res) => {
          if (res.confirm) {
            // 清除后端会话
            await clearSession(this.sessionId)
            // 清空本地数据
            this.messages = []
            this.sessionId = ''
            this.historyRounds = 0
            this.inputText = ''
          }
        }
      })
    }
  }
}
</script>

<style lang="scss">
/* ========== 全局 ========== */
.chat-container {
  display: flex;
  flex-direction: column;
  height: 100vh;
  background: #f7f6f3;
}

/* ========== 顶部导航 ========== */
.header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 24rpx 32rpx;
  background: #fafaf8;
  border-bottom: 1rpx solid #ececec;
}
.header-title {
  font-size: 30rpx;
  font-weight: 600;
  color: #2c2c2c;
  letter-spacing: 1rpx;
}
.header-right {
  display: flex;
  align-items: center;
  gap: 12rpx;
}
.header-rounds {
  font-size: 22rpx;
  color: #7a9a8a;
  background: #eaf0ec;
  padding: 4rpx 14rpx;
  border-radius: 20rpx;
}
.header-action {
  font-size: 26rpx;
  color: #999;
  padding: 8rpx 16rpx;
  border-radius: 8rpx;
}
.header-action:active {
  background: #ececec;
  color: #2c2c2c;
}

/* ========== 欢迎区域 ========== */
.welcome-msg {
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: 60rpx 40rpx 40rpx;
}
.welcome-avatar {
  width: 100rpx;
  height: 100rpx;
  border-radius: 50%;
  background: #7a9a8a;
  display: flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 24rpx;
}
.welcome-avatar-text {
  font-size: 44rpx;
  color: #fafaf8;
  font-weight: 500;
}
.welcome-title {
  font-size: 32rpx;
  font-weight: 500;
  color: #2c2c2c;
  margin-bottom: 12rpx;
}
.welcome-desc {
  font-size: 26rpx;
  color: #999;
  text-align: center;
  line-height: 1.6;
}

/* ========== 快捷提问 ========== */
.quick-questions {
  padding: 24rpx 32rpx 8rpx;
}
.quick-label {
  font-size: 24rpx;
  color: #999;
  margin-bottom: 16rpx;
  display: block;
}
.quick-list {
  display: flex;
  flex-wrap: wrap;
  gap: 12rpx;
}
.quick-chip {
  background: #f0eeea;
  border: 1rpx solid #e0ded9;
  border-radius: 32rpx;
  padding: 12rpx 22rpx;
  font-size: 26rpx;
  color: #4a4a4a;
  transition: all 0.2s;
}
.quick-chip:active {
  background: #7a9a8a;
  border-color: #7a9a8a;
  color: #fff;
}

/* ========== 消息列表 ========== */
.messages {
  flex: 1;
  padding: 16rpx 24rpx 32rpx;
  box-sizing: border-box;
}

/* ========== 消息行 ========== */
.msg-row {
  display: flex;
  margin-bottom: 28rpx;
  align-items: flex-start;
  animation: fadeIn 0.3s ease;
}
@keyframes fadeIn {
  from { opacity: 0; transform: translateY(8rpx); }
  to { opacity: 1; transform: translateY(0); }
}
.user-row {
  flex-direction: row-reverse;
}

/* 头像 */
.avatar {
  width: 64rpx;
  height: 64rpx;
  border-radius: 50%;
  margin-top: 6rpx;
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 26rpx;
  font-weight: 500;
}
.user-avatar {
  background: #b8b5af;
  color: #fafaf8;
  margin-left: 16rpx;
}
.ai-avatar {
  background: #7a9a8a;
  color: #fafaf8;
  margin-right: 16rpx;
}
.avatar-text {
  font-size: 26rpx;
  line-height: 1;
}

/* ========== 气泡 ========== */
.bubble {
  max-width: 72%;
  padding: 20rpx 24rpx;
  border-radius: 20rpx;
  font-size: 28rpx;
  line-height: 1.7;
  word-wrap: break-word;
  letter-spacing: 0.3rpx;
}
.user-bubble {
  background: #e8e6e1;
  color: #2c2c2c;
  border-top-right-radius: 4rpx;
}
.ai-bubble {
  background: #fafaf8;
  color: #2c2c2c;
  border: 1rpx solid #ececec;
  border-top-left-radius: 4rpx;
}
.bubble-text {
  white-space: pre-wrap;
  word-break: break-all;
}

/* ========== 消息元信息标签 ========== */
.msg-meta {
  display: flex;
  gap: 10rpx;
  margin-bottom: 10rpx;
}
.meta-tag {
  font-size: 20rpx;
  padding: 2rpx 12rpx;
  border-radius: 8rpx;
  line-height: 1.6;
}
.meta-intent {
  background: #eaf0ec;
  color: #5a8a6a;
}
.meta-rag {
  background: #e6f1fb;
  color: #378ADD;
}
.meta-no-rag {
  background: #f5f0e8;
  color: #b8a06a;
}

/* ========== 参考资料 ========== */
.sources {
  margin-top: 20rpx;
  padding-top: 16rpx;
  border-top: 1rpx solid #ececec;
}
.sources-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 12rpx;
}
.sources-label {
  font-size: 22rpx;
  color: #999;
  font-weight: 500;
}
.sources-toggle {
  font-size: 22rpx;
  color: #7a9a8a;
}
.source-item {
  background: #f7f6f3;
  padding: 14rpx 16rpx;
  border-radius: 10rpx;
  margin-bottom: 8rpx;
  border-left: 2rpx solid #b8b5af;
}
.source-item:last-child {
  margin-bottom: 0;
}
.source-name {
  font-size: 24rpx;
  color: #2c2c2c;
  font-weight: 500;
  display: inline-block;
  margin-bottom: 4rpx;
}
.source-score {
  font-size: 20rpx;
  color: #7a9a8a;
  margin-left: 8rpx;
  display: inline;
}
.source-text {
  font-size: 24rpx;
  color: #6b6b6b;
  line-height: 1.6;
  display: block;
  margin-top: 4rpx;
}

/* ========== 加载动画 ========== */
.loading-bubble {
  display: flex;
  align-items: center;
  padding: 24rpx 28rpx;
}
.loading-text {
  font-size: 22rpx;
  color: #999;
  margin-left: 12rpx;
}
.dot-inner {
  width: 10rpx;
  height: 10rpx;
  border-radius: 50%;
  background: #b8b5af;
  margin: 0 4rpx;
  animation: bounce 1.4s infinite ease-in-out;
}
.dot-inner:nth-child(2) { animation-delay: 0.2s; }
.dot-inner:nth-child(3) { animation-delay: 0.4s; }
@keyframes bounce {
  0%, 80%, 100% { transform: scale(0.6); opacity: 0.4; }
  40% { transform: scale(1); opacity: 1; }
}

/* ========== 输入栏 ========== */
.input-bar {
  display: flex;
  padding: 16rpx 20rpx;
  padding-bottom: calc(16rpx + env(safe-area-inset-bottom));
  background: #fafaf8;
  border-top: 1rpx solid #ececec;
  align-items: center;
}
.input-wrap {
  flex: 1;
  background: #f0eeea;
  border-radius: 40rpx;
  padding: 0 24rpx;
  margin-right: 12rpx;
  display: flex;
  align-items: center;
  transition: background 0.2s;
}
.input-wrap:focus-within {
  background: #e8e6e1;
}
.input {
  flex: 1;
  height: 72rpx;
  font-size: 28rpx;
  color: #2c2c2c;
}
.send-btn {
  background: #d8d5cf;
  border-radius: 40rpx;
  padding: 0 32rpx;
  height: 72rpx;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: all 0.2s;
}
.send-btn-active {
  background: #7a9a8a;
}
.send-btn-active:active {
  opacity: 0.85;
  transform: scale(0.97);
}
.send-btn-text {
  color: #fff;
  font-size: 28rpx;
  font-weight: 500;
  letter-spacing: 1rpx;
}
</style>
