'use client'

import { useEffect, useRef, useState } from 'react'
import { enterpriseOntologyApi } from '@/lib/api/enterprise-ontology'
import type { EnterpriseOntologyHeaders } from '@/types/enterprise-ontology'

export function useOntologyBinding(sessionKey: string, datasetId: string) {
  const [progress, setProgress] = useState('')
  const current = useRef<AbortController | null>(null)
  useEffect(() => {
    setProgress('')
    return () => current.current?.abort()
  }, [sessionKey, datasetId])

  async function bind(ontologyId: string, versionId: string, headers?: EnterpriseOntologyHeaders) {
    current.current?.abort()
    const controller = new AbortController()
    current.current = controller
    setProgress('正在检查文档…')
    try {
      return await enterpriseOntologyApi.bindDataset(ontologyId, versionId, datasetId, {
        headers,
        signal: controller.signal,
        onProgress: (job) => {
          if (!controller.signal.aborted && job.total) {
            setProgress(
              `已准备 ${job.prepared} / ${job.total} 份文档${job.reused ? '，复用 ' + job.reused + ' 份' : ''}`,
            )
          }
        },
      })
    } finally {
      if (current.current === controller) {
        current.current = null
        setProgress('')
      }
    }
  }
  return { bind, progress }
}
