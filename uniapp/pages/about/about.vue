<template>
  <view class="about">
    <view class="header">
      <view class="title">重庆文旅助手</view>
      <view class="subtitle">Multi-Agent · RAG · ReAct · 混合检索</view>
    </view>

    <view class="section">
      <view class="section-title">简介</view>
      <view class="section-content">
        本项目基于 RAG（检索增强生成）技术，
        结合本地大语言模型与重庆文旅知识库，
        为游客提供准确、及时的旅游咨询服务。
      </view>
    </view>

    <view class="section">
      <view class="section-title">技术栈</view>
      <view class="tech-list">
        <view class="tech-item">
          <text class="tech-name">Agent 编排</text>
          <text class="tech-desc">LangGraph StateGraph</text>
        </view>
        <view class="tech-item">
          <text class="tech-name">检索</text>
          <text class="tech-desc">向量 + BM25 混合检索</text>
        </view>
        <view class="tech-item">
          <text class="tech-name">精排</text>
          <text class="tech-desc">BGE-Reranker-v2-m3</text>
        </view>
        <view class="tech-item">
          <text class="tech-name">工具调用</text>
          <text class="tech-desc">ReAct（天气查询）</text>
        </view>
      </view>
    </view>

    <view class="section">
      <view class="section-title">知识库</view>
      <view class="section-content">
        10 篇重庆文旅真实资料：洪崖洞、解放碑、磁器口古镇、长江三峡、
        重庆火锅、重庆小面、重庆交通、长江索道、南山一棵树、两江夜游。
      </view>
    </view>

    <view class="section">
      <view class="section-title">项目信息</view>
      <view class="section-content">
        个人独立项目 · 2026.05-2026.07
      </view>
    </view>
  </view>
</template>

<script>
export default {
  data() {
    return {}
  }
}
</script>

<style lang="scss">
.about {
  min-height: 100vh;
  background: #f7f6f3;
  padding: 32rpx 28rpx;
  padding-bottom: calc(32rpx + env(safe-area-inset-bottom));
}

/* 顶部标题 */
.header {
  padding: 40rpx 0 32rpx;
  border-bottom: 1rpx solid #ececec;
  margin-bottom: 32rpx;
}
.title {
  font-size: 36rpx;
  font-weight: 600;
  color: #2c2c2c;
  letter-spacing: 1rpx;
  margin-bottom: 8rpx;
}
.subtitle {
  font-size: 24rpx;
  color: #999;
  letter-spacing: 0.5rpx;
}

/* 区块 */
.section {
  margin-bottom: 36rpx;
  padding: 28rpx 24rpx;
  background: #fafaf8;
  border: 1rpx solid #ececec;
  border-radius: 16rpx;
}
.section-title {
  font-size: 26rpx;
  font-weight: 600;
  color: #2c2c2c;
  margin-bottom: 16rpx;
  letter-spacing: 0.5rpx;
}
.section-content {
  font-size: 26rpx;
  color: #6b6b6b;
  line-height: 1.75;
  letter-spacing: 0.3rpx;
}

/* 技术栈列表 */
.tech-list {
  display: flex;
  flex-direction: column;
}
.tech-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 14rpx 0;
  border-bottom: 1rpx solid #f0eeea;
}
.tech-item:last-child {
  border-bottom: none;
}
.tech-name {
  font-size: 26rpx;
  color: #2c2c2c;
  font-weight: 500;
}
.tech-desc {
  font-size: 24rpx;
  color: #6b6b6b;
}
</style>
