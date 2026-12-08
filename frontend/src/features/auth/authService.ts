import { apiRequest } from '../../lib/api/client'

export interface TokenResponse {
  access_token: string
  token_type: string
}

export interface UserProfile {
  id: number
  email: string
  role: string
  is_active: boolean
  created_at: string
}

export async function loginUser(
  email: string,
  password: string,
): Promise<TokenResponse> {
  const formData = new URLSearchParams()

  // FastAPI OAuth2PasswordRequestForm expects email in "username".
  formData.set('username', email)
  formData.set('password', password)

  return apiRequest<TokenResponse>('/auth/login', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/x-www-form-urlencoded',
    },
    body: formData,
  })
}

export async function getCurrentUser(
  accessToken: string,
): Promise<UserProfile> {
  return apiRequest<UserProfile>(
    '/auth/me',
    { method: 'GET' },
    accessToken,
  )
}
