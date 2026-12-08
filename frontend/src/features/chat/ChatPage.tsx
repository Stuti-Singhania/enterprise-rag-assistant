
import { useState, type FormEvent } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  ArrowLeft,
  FileText,
  MessageSquare,
  Send,
  ShieldCheck,
} from 'lucide-react'

import { useAuth } from '../auth/useAuth'
import { ApiError } from '../../lib/api/client'
import {
  askQuestion,
  type SourceReference,
} from './chatService'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
  sources?: SourceReference[]
  retrievedChunks?: number
}

function ChatPage() {
  const navigate = useNavigate()

  const { user, accessToken, logout } = useAuth()

  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [question, setQuestion] = useState('')
  const [isSending, setIsSending] = useState(false)
  const [error, setError] = useState('')

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()

    const trimmedQuestion = question.trim()

    if (!trimmedQuestion || isSending) {
      return
    }

    if (!accessToken) {
      logout()
      navigate('/login', { replace: true })
      return
    }

    setError('')
    setQuestion('')
    setIsSending(true)

    setMessages((previous) => [
      ...previous,
      {
        role: 'user',
        content: trimmedQuestion,
      },
    ])

    try {
      const response = await askQuestion(
        trimmedQuestion,
        accessToken,
      )

      console.log(
        'RAW RAG ANSWER:',
        JSON.stringify(response.answer),
    )

      setMessages((previous) => [
        ...previous,
        {
          role: 'assistant',
          content: response.answer,
          sources: response.sources,
          retrievedChunks: response.retrieved_chunks,
        },
      ])
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        logout()
        navigate('/login', { replace: true })
        return
      }

      setError(
        err instanceof Error
          ? err.message
          : 'Unable to generate an answer. Please try again.',
      )
    } finally {
      setIsSending(false)
    }
  }

  return (
    <main className="flex min-h-screen flex-col bg-slate-50">

      {/* Header */}
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex w-full max-w-6xl items-center justify-between px-6 py-4">

          <div className="flex items-center gap-3">
            <div className="rounded-xl bg-indigo-600 p-2 text-white">
              <ShieldCheck size={23} />
            </div>

            <div>
              <h1 className="font-bold text-slate-900">
                Enterprise RAG Assistant
              </h1>

              <p className="text-xs text-slate-500">
                Secure knowledge workspace
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <span className="hidden rounded-full bg-indigo-50 px-3 py-1 text-xs font-semibold text-indigo-700 sm:inline">
              {user?.role}
            </span>

            <button
              type="button"
              onClick={() => navigate('/')}
              className="flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-2 text-sm text-slate-600 hover:bg-slate-50"
            >
              <ArrowLeft size={16} />
              Dashboard
            </button>
          </div>

        </div>
      </header>

      {/* Chat area */}
      <section className="mx-auto flex w-full max-w-4xl flex-1 flex-col px-4 py-8">

        <div className="mb-8 text-center">
          <div className="mx-auto mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-indigo-100 text-indigo-600">
            <MessageSquare size={26} />
          </div>

          <h2 className="text-2xl font-bold text-slate-900">
            Knowledge Assistant
          </h2>

          <p className="mt-2 text-sm text-slate-500">
            Ask questions about your authorized organizational documents.
          </p>
        </div>

        {/* Messages */}
        <div
          className="flex-1 space-y-6 pb-6"
          aria-live="polite"
        >
          {messages.length === 0 && (
            <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-8 text-center">
              <MessageSquare
                size={30}
                className="mx-auto text-indigo-500"
              />

              <h3 className="mt-4 font-semibold text-slate-800">
                How can I help you today?
              </h3>

              <p className="mt-2 text-sm text-slate-500">
                Ask a question about your organization's documents.
              </p>
            </div>
          )}

          {messages.map((message, index) => (
            <div
              key={index}
              className={
                message.role === 'user'
                  ? 'flex justify-end'
                  : 'flex justify-start'
              }
            >
              <div
                className={
                  message.role === 'user'
                    ? 'max-w-[85%] rounded-2xl rounded-br-sm bg-indigo-600 p-4 text-white'
                    : 'w-full max-w-[95%] rounded-2xl rounded-bl-sm border border-slate-200 bg-white p-5 shadow-sm'
                }
              >
                <div
                    className={`text-sm leading-7 ${
                        message.role === 'user' ? 'text-white' : 'text-slate-700'
                    }`}
                >
                    <ReactMarkdown
                        remarkPlugins={[remarkGfm]}
                        components={{
                        p: ({ children }) => (
                            <p className="mb-3 last:mb-0 leading-7">
                            {children}
                            </p>
                        ),
                        strong: ({ children }) => (
                            <strong className="font-bold text-slate-900">
                            {children}
                            </strong>
                        ),
                        em: ({ children }) => (
                            <em className="italic">{children}</em>
                        ),
                        h1: ({ children }) => (
                            <h1 className="mb-3 text-xl font-bold text-slate-900">
                            {children}
                            </h1>
                        ),
                        h2: ({ children }) => (
                            <h2 className="mb-2 text-lg font-bold text-slate-900">
                            {children}
                            </h2>
                        ),
                        h3: ({ children }) => (
                            <h3 className="mb-2 text-base font-semibold text-slate-900">
                            {children}
                            </h3>
                        ),
                        ul: ({ children }) => (
                            <ul className="mb-3 list-disc space-y-1 pl-6">
                            {children}
                            </ul>
                        ),
                        ol: ({ children }) => (
                            <ol className="mb-3 list-decimal space-y-1 pl-6">
                            {children}
                            </ol>
                        ),
                        li: ({ children }) => (
                            <li className="pl-1">{children}</li>
                        ),
                        blockquote: ({ children }) => (
                            <blockquote className="my-3 border-l-4 border-indigo-300 pl-4 italic text-slate-600">
                            {children}
                            </blockquote>
                        ),
                        table: ({ children }) => (
                            <table className="my-3 w-full border-collapse text-left text-sm">
                            {children}
                            </table>
                        ),
                        th: ({ children }) => (
                            <th className="border border-slate-200 bg-slate-50 p-2 font-semibold">
                            {children}
                            </th>
                        ),
                        td: ({ children }) => (
                            <td className="border border-slate-200 p-2">
                            {children}
                            </td>
                        ),
                        pre: ({ children }) => (
                            <pre className="my-3 overflow-x-auto rounded-lg bg-slate-900 p-4 text-xs text-white">
                            {children}
                            </pre>
                        ),
                        code: ({ children }) => (
                            <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-xs text-indigo-700">
                            {children}
                            </code>
                        ),
                        }}
                    >
                    {message.content}
                </ReactMarkdown>
                </div>

                {message.role === 'assistant' && (
                  <>
                    {typeof message.retrievedChunks === 'number' && (
                      <p className="mt-4 text-xs text-slate-400">
                        Retrieved chunks: {message.retrievedChunks}
                      </p>
                    )}

                    {message.sources && message.sources.length > 0 && (
                      <div className="mt-5 border-t border-slate-100 pt-4">
                        <h4 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-700">
                          <FileText size={16} className="text-indigo-600" />
                          Source references
                        </h4>

                        <div className="space-y-2">
                          {message.sources.map((source, sourceIndex) => (
                            <div
                              key={`${source.source}-${source.page}-${sourceIndex}`}
                              className="flex items-center justify-between gap-3 rounded-lg bg-slate-50 px-3 py-3"
                            >
                              <span className="break-all text-xs font-medium text-slate-700">
                                {source.source}
                              </span>

                              {source.page !== null && (
                                <span className="shrink-0 rounded-md bg-indigo-100 px-2 py-1 text-xs text-indigo-700">
                                  Page {source.page}
                                </span>
                              )}
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </>
                )}
              </div>
            </div>
          ))}

          {isSending && (
            <div className="flex justify-start">
              <div className="rounded-xl border border-slate-200 bg-white px-5 py-4 text-sm text-slate-500">
                Searching authorized documents and generating an answer...
              </div>
            </div>
          )}
        </div>

        {/* Error display */}
        {error && (
          <div
            role="alert"
            className="mb-4 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700"
          >
            {error}
          </div>
        )}

        {/* Question input */}
        <form
          onSubmit={handleSubmit}
          className="sticky bottom-0 rounded-2xl border border-slate-200 bg-white p-3 shadow-lg"
        >
          <textarea
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="Ask your organization a question..."
            rows={2}
            maxLength={4000}
            disabled={isSending}
            className="w-full resize-none bg-transparent p-3 text-sm text-slate-800 outline-none placeholder:text-slate-400 disabled:opacity-60"
          />

          <div className="flex items-center justify-between border-t border-slate-100 pt-3">
            <span className="text-xs text-slate-400">
              {question.length}/4000 characters
            </span>

            <button
              type="submit"
              disabled={!question.trim() || isSending}
              className="flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isSending ? 'Generating...' : 'Send'}
              <Send size={15} />
            </button>
          </div>
        </form>

        <p className="mt-4 text-center text-xs text-slate-400">
          Responses are generated from documents your account is authorized to access.
        </p>
      </section>
    </main>
  )
}

export default ChatPage
