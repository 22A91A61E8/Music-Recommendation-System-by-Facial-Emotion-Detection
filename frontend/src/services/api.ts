import axios, { AxiosError } from 'axios'

const baseURL = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000/api/v1'

export const api = axios.create({
  baseURL,
  timeout: 30000,
})

function getAccessToken() {
  return localStorage.getItem('access_token')
}

function getRefreshToken() {
  return localStorage.getItem('refresh_token')
}

api.interceptors.request.use((config) => {
  const token = getAccessToken()
  if (token) {
    config.headers.Authorization = `Bearer ${token}`
  }
  return config
})

let refreshing = false
type PendingRequest = {
  resolve: (token: string) => void
  reject: (error: unknown) => void
}

let queue: PendingRequest[] = []

function resolveQueue(token: string) {
  queue.forEach((request) => request.resolve(token))
  queue = []
}

function rejectQueue(error: unknown) {
  queue.forEach((request) => request.reject(error))
  queue = []
}

api.interceptors.response.use(
  (response) => response,
  async (error: AxiosError) => {
    const originalRequest = error.config
    if (!originalRequest) {
      return Promise.reject(error)
    }

    if (error.response?.status !== 401 || (originalRequest as any)._retry) {
      return Promise.reject(error)
    }

    const refreshToken = getRefreshToken()
    if (!refreshToken) {
      return Promise.reject(error)
    }

    if (refreshing) {
      return new Promise((resolve, reject) => {
        queue.push({
          resolve: (token: string) => {
            originalRequest.headers = originalRequest.headers ?? {}
            originalRequest.headers.Authorization = `Bearer ${token}`
            resolve(api(originalRequest))
          },
          reject: (refreshError: unknown) => reject(refreshError),
        })
      })
    }

    refreshing = true
    ;(originalRequest as any)._retry = true

    try {
      const response = await axios.post(`${baseURL}/auth/refresh`, { refresh_token: refreshToken })
      const { access_token, refresh_token } = response.data
      localStorage.setItem('access_token', access_token)
      localStorage.setItem('refresh_token', refresh_token)
      resolveQueue(access_token)
      originalRequest.headers = originalRequest.headers ?? {}
      originalRequest.headers.Authorization = `Bearer ${access_token}`
      return api(originalRequest)
    } catch (refreshError) {
      localStorage.removeItem('access_token')
      localStorage.removeItem('refresh_token')
      localStorage.removeItem('user')
      rejectQueue(refreshError)
      return Promise.reject(refreshError)
    } finally {
      refreshing = false
    }
  },
)
