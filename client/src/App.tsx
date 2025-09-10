import React, { useState } from 'react'

// Use dev proxy (/api) to avoid CORS and match vite.config.ts
const API_BASE = '/api'

export default function App() {
  const [file, setFile] = useState<File | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [responseJson, setResponseJson] = useState<any | null>(null)

  const onFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    setFile(e.target.files?.[0] || null)
  }

  const onSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError(null)
    setResponseJson(null)
    if (!file) {
      setError('Please choose a file')
      return
    }
    const form = new FormData()
    form.append('file', file)
    setLoading(true)
    try {
      const res = await fetch(`${API_BASE}/extract-tables`, {
        method: 'POST',
        body: form
      })
      if (!res.ok) {
        const text = await res.text()
        throw new Error(`${res.status} ${text}`)
      }
      const data = await res.json()
      setResponseJson(data)
    } catch (err: any) {
      setError(err.message || 'Request failed')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div style={{ maxWidth: 900, margin: '2rem auto', fontFamily: 'sans-serif' }}>
      <h2>Table Extraction Client</h2>
      <form onSubmit={onSubmit} style={{ marginBottom: '1rem' }}>
        <input type="file" accept=".pdf,image/png,image/jpeg" onChange={onFileChange} />
        <button type="submit" disabled={loading} style={{ marginLeft: '0.5rem' }}>
          {loading ? 'Uploading…' : 'Upload & Extract'}
        </button>
      </form>
      {error && (
        <div style={{ color: 'white', background: '#c0392b', padding: '0.5rem', borderRadius: 4 }}>
          {error}
        </div>
      )}
      {responseJson && (
        <>
          <h3>Raw JSON</h3>
          <pre style={{
            background: '#111', color: '#0f0', padding: '1rem', borderRadius: 6,
            whiteSpace: 'pre-wrap', wordBreak: 'break-word', overflowX: 'auto'
          }}>
{JSON.stringify(responseJson, null, 2)}
          </pre>

          {Array.isArray(responseJson?.extracted_tables) && responseJson.extracted_tables.length > 0 && (
            <div style={{ marginTop: '1.5rem' }}>
              <h3>Rendered Tables</h3>
              {responseJson.extracted_tables.map((tbl: any) => (
                <div key={`${tbl.source_page}-${tbl.table_id}`} style={{ marginBottom: '1rem' }}>
                  <div style={{ fontWeight: 600, marginBottom: 6 }}>
                    Table #{tbl.table_id} (page {tbl.source_page})
                  </div>
                  <div style={{ overflowX: 'auto' }}>
                    <table style={{ borderCollapse: 'collapse', width: '100%' }}>
                      <thead>
                        <tr>
                          {(tbl.headers || []).map((h: string, idx: number) => (
                            <th key={idx} style={{ border: '1px solid #ccc', padding: 6, background: '#f5f5f5', textAlign: 'left' }}>{h}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {(tbl.rows || []).map((row: any[], rIdx: number) => (
                          <tr key={rIdx}>
                            {row.map((cell: any, cIdx: number) => (
                              <td key={cIdx} style={{ border: '1px solid #ddd', padding: 6 }}>{String(cell ?? '')}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  )
}


