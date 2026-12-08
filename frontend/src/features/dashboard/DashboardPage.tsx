
import { useNavigate } from 'react-router-dom'
import {
  ShieldCheck,
  LogOut,
  MessageSquare,
  User,
  ArrowRight,
} from 'lucide-react'

import { useAuth } from '../auth/useAuth'

function DashboardPage() {
  const { user, logout } = useAuth()
  const navigate = useNavigate()

  function handleLogout() {
    logout()
    navigate('/login', { replace: true })
  }

  if (!user) {
    return null
  }

  return (
    <main className="min-h-screen bg-slate-50">
      {/* Header */}
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="rounded-xl bg-indigo-600 p-2 text-white">
              <ShieldCheck size={23} />
            </div>

            <span className="font-bold text-slate-900">
              Enterprise RAG Assistant
            </span>
          </div>

          <button
            type="button"
            onClick={handleLogout}
            className="flex items-center gap-2 rounded-lg border border-slate-200 px-4 py-2 text-sm font-medium text-slate-600 transition hover:bg-slate-50"
          >
            <LogOut size={16} />
            Sign out
          </button>
        </div>
      </header>

      {/* Dashboard content */}
      <div className="mx-auto max-w-7xl px-6 py-12">
        <section>
          <p className="text-sm font-medium text-indigo-600">
            ENTERPRISE WORKSPACE
          </p>

          <h1 className="mt-3 text-3xl font-bold text-slate-900">
            Welcome back, {user.email.split('@')[0]}
          </h1>

          <p className="mt-3 text-slate-500">
            Your organization's knowledge assistant is ready.
          </p>
        </section>

        {/* Dashboard cards */}
        <section className="mt-10 grid gap-6 md:grid-cols-2">

          {/* Account information */}
          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="flex items-center gap-3">
              <User className="text-indigo-600" />

              <h2 className="font-semibold text-slate-900">
                Account information
              </h2>
            </div>

            <div className="mt-6 space-y-4 text-sm">
              <div>
                <p className="text-slate-400">Email</p>

                <p className="mt-1 font-medium text-slate-800">
                  {user.email}
                </p>
              </div>

              <div>
                <p className="text-slate-400">Assigned role</p>

                <p className="mt-1 font-semibold text-indigo-600">
                  {user.role}
                </p>
              </div>

              <div>
                <p className="text-slate-400">Account status</p>

                <p
                  className={`mt-1 font-medium ${
                    user.is_active
                      ? 'text-emerald-600'
                      : 'text-red-600'
                  }`}
                >
                  {user.is_active ? 'Active' : 'Inactive'}
                </p>
              </div>
            </div>
          </div>

          {/* Knowledge assistant */}
          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="flex items-center gap-3">
              <MessageSquare className="text-indigo-600" />

              <h2 className="font-semibold text-slate-900">
                Knowledge assistant
              </h2>
            </div>

            <p className="mt-5 text-sm leading-6 text-slate-500">
              Ask questions about your organization's authorized documents
              and receive AI-generated answers with source references.
            </p>

            <div className="mt-6 rounded-xl bg-indigo-50 p-4">
              <p className="text-sm font-semibold text-indigo-700">
                Your AI assistant is ready
              </p>

              <p className="mt-1 text-xs leading-5 text-indigo-600">
                Get answers from organizational knowledge using secure,
                role-based document retrieval.
              </p>
            </div>

            <button
              type="button"
              onClick={() => navigate('/chat')}
              className="mt-6 flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700 focus:outline-none focus:ring-4 focus:ring-indigo-500/20"
            >
              Open knowledge assistant
              <ArrowRight size={17} />
            </button>
          </div>

        </section>
      </div>
    </main>
  )
}

export default DashboardPage
