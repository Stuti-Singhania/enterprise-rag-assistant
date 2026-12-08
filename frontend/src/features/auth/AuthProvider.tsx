import { useState, type ReactNode } from 'react'
import {
  getCurrentUser,
  loginUser,
  type UserProfile,
} from './authService'
import { AuthContext, type AuthContextValue } from './AuthContext'

interface AuthProviderProps {
  children: ReactNode
}

export function AuthProvider({ children }: AuthProviderProps) {
  const [user, setUser] = useState<UserProfile | null>(null)
  const [accessToken, setAccessToken] = useState<string | null>(null)
  const [isLoading, setIsLoading] = useState(false)

  async function login(email: string, password: string) {
    setIsLoading(true)

    try {
      const tokenResponse = await loginUser(email, password)

      const profile = await getCurrentUser(
        tokenResponse.access_token,
      )

      if (!profile.is_active) {
        throw new Error('This account is inactive.')
      }

      setAccessToken(tokenResponse.access_token)
      setUser(profile)
    } finally {
      setIsLoading(false)
    }
  }

  function logout() {
    setAccessToken(null)
    setUser(null)
  }

  const value: AuthContextValue = {
    user,
    accessToken,
    isAuthenticated: Boolean(user && accessToken),
    isLoading,
    login,
    logout,
  }

  return (
    <AuthContext.Provider value={value}>
      {children}
    </AuthContext.Provider>
  )
}
