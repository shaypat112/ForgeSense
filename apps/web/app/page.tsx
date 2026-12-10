"use client";

import { useEffect, useState, type FormEvent } from "react";

const api = "http://127.0.0.1:8000";
const decisions = {
  no_anomaly_detected: "No anomaly detected",
  review: "Review recommended",
  uncertain: "Uncertain",
};

type Profile = {
  profile_id: string;
  machine_type: string;
  enrollment_count: number;
  ready: boolean;
};
type Inspection = {
  decision: keyof typeof decisions;
  score: number | null;
  threshold: number | null;
  reason_codes: string[];
  enrollment_count: number;
  profile_id: string;
};
type Metrics = {
  total: number;
  coverage: number | null;
  decided_fpr: number | null;
  decided_recall: number | null;
};
type Summary = {
  run_id: string;
  dataset_kind: "fixture" | "benchmark";
  machine_type: string;
  overall: Metrics;
  by_domain: Record<string, Metrics>;
};
type Result<T> =
  | { state: "idle" | "loading" }
  | { state: "error"; message: string }
  | { state: "success"; value: T };

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(api + path, {
      ...options,
      cache: "no-store",
      signal: AbortSignal.timeout(30000),
    });
  } catch {
    throw new Error("Could not reach the local API. Check that it is running on port 8000.");
  }
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new Error(typeof error?.detail === "string" ? error.detail : `Request failed (${response.status}).`);
  }
  return response.json();
}

function message(error: unknown) {
  return error instanceof Error ? error.message : "The request failed.";
}

function metric(value: number | null) {
  return value === null ? "Unavailable" : new Intl.NumberFormat("en", {
    maximumSignificantDigits: 6,
  }).format(value);
}


function percent(value: number | null) {
  return value === null ? "Unavailable" : new Intl.NumberFormat("en", {
    style: "percent", maximumFractionDigits: 1,
  }).format(value);
}

export default function Demo() {
  const [profiles, setProfiles] = useState<Result<Profile[]>>({ state: "idle" });
  const [inspection, setInspection] = useState<Result<Inspection>>({ state: "idle" });
  const [summary, setSummary] = useState<Result<Summary>>({ state: "idle" });

  async function loadProfiles() {
    setProfiles({ state: "loading" });
    try {
      const value = await request<Profile[]>("/v1/profiles");
      setProfiles({ state: "success", value: value.filter(profile => profile.ready) });

    } catch (error) {
      setProfiles({ state: "error", message: message(error) });
    }
  }

  useEffect(() => { void loadProfiles(); }, []);

  async function inspect(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const file = data.get("wav");
    if (!(file instanceof File) || file.size === 0 || file.size > 10000000) {
      setInspection({ state: "error", message: "Choose a nonempty WAV file up to 10 MB." });
      return;
    }
    // Use a generic multipart filename so the original filename stays in the browser.
    data.set("wav", file, "clip.wav");
    setInspection({ state: "loading" });
    try {
      const value = await request<Inspection>("/v1/inspect", { method: "POST", body: data });
      setInspection({ state: "success", value });
    } catch (error) {
      setInspection({ state: "error", message: message(error) });
    }
  }

  async function loadSummary(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const id = new FormData(event.currentTarget).get("run_id") as string;
    if (!/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$/.test(id)) {
      setSummary({ state: "error", message: "Enter a valid run ID." });
      return;
    }
    setSummary({ state: "loading" });
    try {
      const value = await request<Summary>(`/v1/runs/${encodeURIComponent(id)}/summary`);
      setSummary({ state: "success", value });
    } catch (error) {
      setSummary({ state: "error", message: message(error) });
    }
  }

  const available = profiles.state === "success" ? profiles.value : [];
  const result = inspection.state === "success" ? inspection.value : null;
  const run = summary.state === "success" ? summary.value : null;

  return (
    <main>
      <header>
        <p className="brand">ForgeSense</p>
        <h1>Acoustic inspection</h1>
        <p>Compare a machine recording with a local reference profile.</p>
        <p className="advisory">Experimental advisory tool. Follow your usual inspection and maintenance procedures.</p>
      </header>
      <section aria-labelledby="inspection-title">
        <h2 id="inspection-title">Inspect a recording</h2>
        <div role="status">
          {(profiles.state === "idle" || profiles.state === "loading") && <p>Loading profiles…</p>}
          {profiles.state === "success" && !available.length && <p>No ready profiles. Start the API with a saved profile.</p>}
        </div>
        {profiles.state === "error" && <p role="alert">{profiles.message}</p>}
        {!available.length && profiles.state !== "loading" &&
          <button type="button" onClick={loadProfiles}>Refresh profiles</button>}
        <form onSubmit={inspect} onChange={() => setInspection({ state: "idle" })}>
          <fieldset disabled={!available.length || inspection.state === "loading"}>
            <label htmlFor="profile">Reference profile</label>
            <select id="profile" name="profile_id" required defaultValue="">
              <option value="" disabled>Select a profile</option>
              {available.map(profile => (
                <option key={profile.profile_id} value={profile.profile_id}>
                  {profile.profile_id} · {profile.machine_type} · {profile.enrollment_count} enrolled
                </option>
              ))}
            </select>
            <label htmlFor="wav">WAV recording</label>
            <input id="wav" name="wav" type="file" accept=".wav,audio/wav" aria-describedby="wav-help" required />
            <p id="wav-help">1–30 seconds, up to 10 MB.</p>
            <button type="submit">Inspect recording</button>
          </fieldset>
        </form>
        {inspection.state === "error" && <p role="alert">{inspection.message}</p>}
        <div role="status">
          {inspection.state === "loading" && <p>Inspecting recording…</p>}
          {result && <div className="result">
            <h3>{decisions[result.decision]}</h3>
            <dl>
              <dt>Profile</dt><dd>{result.profile_id}</dd>
              <dt>Distance score</dt><dd>{metric(result.score)}</dd>
              <dt>Profile threshold</dt><dd>{metric(result.threshold)}</dd>
              <dt>Enrollment clips</dt><dd>{result.enrollment_count}</dd>
            </dl>
            <p>Reasons</p>
            <ul>{result.reason_codes.map(code => <li key={code}>{code.replaceAll("_", " ")}</li>)}</ul>
          </div>}
        </div>
      </section>
      <section aria-labelledby="runs-title">
        <h2 id="runs-title">Evaluation summary</h2>
        <form onSubmit={loadSummary} onChange={() => setSummary({ state: "idle" })}>
          <fieldset disabled={summary.state === "loading"}>
            <label htmlFor="run">Approved run ID</label>
            <input id="run" name="run_id" maxLength={64} required />
            <button type="submit">Load summary</button>
          </fieldset>
        </form>
        {summary.state === "error" && <p role="alert">{summary.message}</p>}
        <div role="status">
          {summary.state === "loading" && <p>Loading run…</p>}
          {run && <p>{run.dataset_kind === "fixture" ? "Synthetic fixture smoke test" : "Benchmark evaluation"} · {run.machine_type}</p>}
        </div>
        {run && <table>
          <caption>Run {run.run_id}</caption>
          <thead><tr><th scope="col">Domain</th><th scope="col">Clips</th><th scope="col">Coverage</th><th scope="col">Decided FPR</th><th scope="col">Decided recall</th></tr></thead>
          <tbody>{Object.entries({ overall: run.overall, ...run.by_domain }).map(([domain, metrics]) => (
            <tr key={domain}><th scope="row">{domain}</th><td>{metrics.total}</td><td>{percent(metrics.coverage)}</td><td>{percent(metrics.decided_fpr)}</td><td>{percent(metrics.decided_recall)}</td></tr>
          ))}</tbody>
        </table>}
      </section>
    </main>
  );
}
