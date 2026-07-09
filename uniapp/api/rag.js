/**
 * 后端 API 调用封装
 * v2.1: 支持多轮对话 (session 管理)
 * - H5 开发环境: localhost:8000
 * - 微信小程序: 需在小程序后台添加 request 合法域名
 * - 真机调试: 手机和电脑需在同一 WiFi 下
 */

// #ifdef H5
const BASE_URL = 'http://localhost:8000'
// #endif

// #ifdef MP-WEIXIN
const BASE_URL = 'http://10.245.238.33:8000'
// #endif

// #ifdef APP-PLUS
const BASE_URL = 'http://10.245.238.33:8000'
// #endif

/**
 * 单轮问答接口 (兼容旧版)
 */
export function askQuestion(question, top_k = 3) {
  return new Promise((resolve, reject) => {
    uni.request({
      url: `${BASE_URL}/api/ask`,
      method: 'POST',
      data: { question, top_k },
      header: { 'Content-Type': 'application/json' },
      timeout: 60000,
      success: (res) => {
        if (res.statusCode === 200) {
          resolve(res.data)
        } else {
          reject(new Error(`HTTP ${res.statusCode}: ${res.data.detail || '请求失败'}`))
        }
      },
      fail: (err) => {
        reject(new Error(err.errMsg || '网络连接失败，请检查后端服务是否启动'))
      }
    })
  })
}

/**
 * ★ 多轮对话接口 (自动管理 session)
 * @param {string} sessionId - 会话ID，首次传空字符串
 * @param {string} question - 用户问题
 * @returns {Promise} { session_id, answer, intent, intent_label, sources, used_rag, history_rounds }
 */
export function sendMessageToSession(sessionId, question) {
  return new Promise((resolve, reject) => {
    uni.request({
      url: `${BASE_URL}/api/chat/session`,
      method: 'POST',
      data: {
        session_id: sessionId || '',
        question: question
      },
      header: { 'Content-Type': 'application/json' },
      timeout: 120000,
      success: (res) => {
        if (res.statusCode === 200) {
          resolve(res.data)
        } else {
          reject(new Error(`HTTP ${res.statusCode}: ${res.data.detail || '请求失败'}`))
        }
      },
      fail: (err) => {
        reject(new Error(err.errMsg || '网络连接失败，请检查后端服务是否启动'))
      }
    })
  })
}

/**
 * 清除会话
 */
export function clearSession(sessionId) {
  if (!sessionId) return Promise.resolve()
  return new Promise((resolve, reject) => {
    uni.request({
      url: `${BASE_URL}/api/chat/clear`,
      method: 'POST',
      data: { session_id: sessionId, question: '' },
      header: { 'Content-Type': 'application/json' },
      timeout: 10000,
      success: () => resolve(),
      fail: (err) => {
        // 清除失败不阻塞用户操作
        console.warn('清除会话失败:', err)
        resolve()
      }
    })
  })
}

/**
 * 纯检索接口（不调大模型）
 */
export function searchDocs(question, top_k = 3) {
  return new Promise((resolve, reject) => {
    uni.request({
      url: `${BASE_URL}/api/search`,
      method: 'POST',
      data: { question, top_k },
      header: { 'Content-Type': 'application/json' },
      timeout: 30000,
      success: (res) => {
        if (res.statusCode === 200) {
          resolve(res.data)
        } else {
          reject(new Error(`HTTP ${res.statusCode}`))
        }
      },
      fail: reject
    })
  })
}

/**
 * 健康检查
 */
export function healthCheck() {
  return new Promise((resolve, reject) => {
    uni.request({
      url: `${BASE_URL}/api/health`,
      method: 'GET',
      timeout: 5000,
      success: (res) => resolve(res.data),
      fail: reject
    })
  })
}
