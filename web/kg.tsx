import { useState } from "react";
import type { KGResponse } from "../lib/types";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export default function KGPage() {
  const [cypher, setCypher] = useState("");
  const [result, setResult] = useState<KGResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  async function submit() {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const r = await fetch(`${API_URL}/kg/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ cypher }),
      });
      if (r.status === 422) {
        setError("Invalid Cypher query.");
        return;
      }
      if (r.status === 503) {
        setError("Backend not ready.");
        return;
      }
      if (!r.ok) {
        setError(`Unexpected status: ${r.status}`);
        return;
      }
      setResult((await r.json()) as KGResponse);
    } catch (e) {
      setError("Network error reaching the backend.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main>
      <h1>KG — Cypher Query</h1>
      <textarea
        value={cypher}
        onChange={(e) => setCypher(e.target.value)}
        placeholder="MATCH (n) RETURN n LIMIT 10"
        rows={4}
        cols={60}
      />
      <div>
        <button onClick={submit} disabled={loading || !cypher}>
          {loading ? "Querying..." : "Run Query"}
        </button>
      </div>
      {error && <p role="alert" data-testid="error">{error}</p>}
      {result && (
        <section>
          <h2>Results (Count: {result.count})</h2>
          <pre data-testid="kg-results">
            {JSON.stringify(result.rows, null, 2)}
          </pre>
        </section>
      )}
    </main>
  );
}