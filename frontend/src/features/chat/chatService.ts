
import { apiRequest } from '../../lib/api/client'

export interface SourceReference {
  source: string
  page: number | null
}

export interface RAGQueryResponse {
  question: string
  answer: string
  sources: SourceReference[]
  retrieved_chunks: number
}

export async function askQuestion(
  question: string,
  accessToken: string,
): Promise<RAGQueryResponse> {
  return apiRequest<RAGQueryResponse>(
    '/rag/query',
    {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ question }),
    },
    accessToken,
  )
}
