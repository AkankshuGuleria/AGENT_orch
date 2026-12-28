import { useEffect, useState, FormEvent } from "react";
import { createRoot } from "react-dom/client";
import {
  Workflow,
  Layers3,
  Network,
  BrainCircuit,
  FolderGit2,
  GitBranch,
  RefreshCw,
  Plus,
  Search,
  ChevronRight,
  CheckCircle2,
  CircleDashed,
  LockKeyhole,
  X,
  CornerDownRight,
  FileCode2,
  BookOpenText,
  ArrowRight,
} from "lucide-react";
import "./app.css";

type Project = { id: string; name: string };
type Task = {
  task_id: string;
  objective: string;
  next_action: string;
  role: string | null;
  status: string;
  owner: string | null;
  version: number;
  acceptance_criteria: string[];
};
type Evidence = {
  rel_path: string;
  line_start: number;
  provenance: string;
  confidence_kind: string;
};
type Claim = {
  memory_id: string;
  topic: string;
  statement: string;
  layer: string;
  status: string;
  rel_path: string;
  line: number;
};
type Edge = {
  source_file: string;
  source_symbol: string;
  target_file: string | null;
  target_symbol: string;
  line: number;
  kind: string;
  confidence_kind: string;
  provenance: string;
};
type Snapshot = {
  snapshot_id: string;
  task: string;
  created_at: string;
  estimated_tokens: number;
  token_budget: number;
};
type Board = {
  tasks: Task[];
  links: { task_id: string; prerequisite: string }[];
  stats: { total_files: number; total_symbols: number };
  branch: string;
  edges: Edge[];
  memory: Claim[];
  snapshots: Snapshot[];
};
type Detail = {
  recent_events: { summary: string; actor: string }[];
  verification_history: {
    command: string;
    result: string;
    currency_status: string;
  }[];
  code_and_test_refs: { rel_path: string; freshness: string }[];
  stale_warnings: string[];
};
const views = ["Tasks", "Architecture", "Memory", "Contexts"] as const;
const icons = [Layers3, Network, BrainCircuit, BookOpenText];
type View = (typeof views)[number];
let token = "";
async function api<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch("/api/projects" + path, {
    cache: "no-store",
    headers: {
      Authorization: "Bearer " + token,
      "Content-Type": "application/json",
    },
    method: body ? "POST" : "GET",
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!response.ok)
    throw Error(
      response.status === 401
        ? "The token was rejected. Check the dashboard terminal."
        : response.status === 422
          ? "Enter a concise objective and next action."
          : "Unable to load this record. Check the workspace and refresh.",
    );
  return response.json();
}
function useRead<T>(path: string, revision: number) {
  const key = path + "#" + revision;
  const [state, set] = useState<{ key: string; data?: T; error?: string }>({
    key: "",
  });
  useEffect(() => {
    let current = true;
    api<T>(path)
      .then((data) => {
        if (current) set({ key, data });
      })
      .catch((e) => {
        if (current) set({ key, error: e.message });
      });
    return () => {
      current = false;
    };
  }, [key]);
  return state.key === key ? state : { key };
}
function Logo() {
  return (
    <div className="brand">
      <Workflow size={31} strokeWidth={2.4} />
      Agent Orch
    </div>
  );
}
function App() {
  const [projects, setProjects] = useState<Project[]>(),
    [id, select] = useState(""),
    [error, fail] = useState(""),
    [view, open] = useState<View>("Tasks"),
    [revision, refresh] = useState(0);
  async function login(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    token = String(new FormData(e.currentTarget).get("token")).trim();
    try {
      const list = await api<Project[]>("");
      setProjects(list);
      select(list[0]?.id ?? "");
      fail("");
    } catch (e) {
      fail((e as Error).message);
    }
  }
  if (!projects)
    return (
      <main className="login">
        <form onSubmit={login}>
          <Logo />
          <h1>Open your workspace</h1>
          <label>
            Session token
            <input name="token" type="password" autoComplete="off" required />
          </label>
          <p>Use the token printed by the dashboard command.</p>
          <button className="primary">
            Connect <ArrowRight size={17} />
          </button>
          <p role="alert">{error}</p>
        </form>
      </main>
    );
  return (
    <div className="shell">
      <aside>
        <Logo />
        <label className="project">
          <FolderGit2 />
          <select
            aria-label="Project"
            value={id}
            onChange={(e) => select(e.target.value)}
          >
            {projects.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>
        </label>
        <nav>
          {views.map((v, i) => {
            const Icon = icons[i];
            return (
              <button
                key={v}
                aria-current={view === v ? "page" : undefined}
                onClick={() => open(v)}
              >
                <Icon size={19} />
                {v}
              </button>
            );
          })}
        </nav>
        <button
          className="disconnect"
          onClick={() => {
            token = "";
            setProjects(undefined);
          }}
        >
          <LockKeyhole size={17} />
          Lock workspace
        </button>
      </aside>
      <main>
        {id ? (
          <Workspace
            key={id + view}
            id={id}
            view={view}
            revision={revision}
            refresh={() => refresh((n) => n + 1)}
          />
        ) : (
          <p>Register a project with agent-orch project add and reconnect.</p>
        )}
      </main>
    </div>
  );
}
function Workspace({
  id,
  view,
  revision,
  refresh,
}: {
  id: string;
  view: View;
  revision: number;
  refresh: () => void;
}) {
  const path = "/" + id;
  const { data: b, error } = useRead<Board>(path, revision);
  const [query, search] = useState(""),
    [selected, pick] = useState(""),
    [creating, create] = useState(false),
    [issue, fail] = useState(""),
    [busy, setBusy] = useState(false);
  async function add(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setBusy(true);
    try {
      const { id } = await api<{ id: string }>(
        path + "/tasks",
        Object.fromEntries(new FormData(e.currentTarget)),
      );
      pick(id);
      search("");
      create(false);
      refresh();
    } catch (e) {
      fail((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  if (!b)
    return (
      <div role="status">
        {error || "Reading workspace..."}
        {error && <button onClick={refresh}>Retry</button>}
      </div>
    );
  const match = (text: string) =>
    text.toLowerCase().includes(query.trim().toLowerCase());
  const tasks = b.tasks.filter((t) =>
    match([t.objective, t.role, t.status, t.owner, t.task_id].join(" ")),
  );
  const current = tasks.find((t) => t.task_id === selected) ?? tasks[0];
  const snapshots = b.snapshots.filter((s) => match(s.task));
  const snapshot =
    snapshots.find((s) => s.snapshot_id === selected) ?? snapshots[0];
  const claims = b.memory.filter((c) =>
    match(c.topic + " " + c.statement + " " + c.layer),
  );
  const edges = b.edges.filter((e) =>
    match(
      [
        e.source_file,
        e.target_file,
        e.source_symbol,
        e.target_symbol,
        e.kind,
      ].join(" "),
    ),
  );
  const count = {
    Tasks: tasks.length,
    Contexts: snapshots.length,
    Memory: claims.length,
    Architecture: edges.length,
  }[view];
  const state = (t: Task) =>
    b.links.some(
      (l) =>
        l.task_id === t.task_id &&
        b.tasks.find((p) => p.task_id === l.prerequisite)?.status !==
          "completed",
    ) && t.status === "open"
      ? "waiting"
      : t.status;
  return (
    <>
      <header>
        <div className="meta">
          <GitBranch size={16} />
          {b.branch || "Local checkout"}
          <span>
            {b.stats.total_files} {b.stats.total_files === 1 ? "file" : "files"}
          </span>
          <span>
            {b.stats.total_symbols}{" "}
            {b.stats.total_symbols === 1 ? "symbol" : "symbols"}
          </span>
        </div>
        <button title="Refresh" aria-label="Refresh" onClick={refresh}>
          <RefreshCw size={17} />
        </button>
      </header>
      <section className="title">
        <h1>
          {view}
          <small>{count}</small>
        </h1>
        {view === "Tasks" && (
          <button
            className="primary"
            onClick={() => {
              create(true);
              fail("");
            }}
          >
            <Plus size={17} />
            New task
          </button>
        )}
      </section>
      {creating && (
        <form className="create" onSubmit={add}>
          <label>
            Objective
            <input name="objective" autoFocus required maxLength={600} />
          </label>
          <label>
            Next action
            <input name="next_action" required maxLength={600} />
          </label>
          <button disabled={busy} className="primary">
            Create task
          </button>
          <button
            type="button"
            aria-label="Cancel"
            onClick={() => create(false)}
          >
            <X size={18} />
          </button>
          {issue && <p role="alert">{issue}</p>}
        </form>
      )}
      <div className="toolbar">
        <label className="filter">
          <Search size={17} />
          <input
            aria-label="Filter"
            type="search"
            value={query}
            onChange={(e) => search(e.target.value)}
            placeholder={"Filter " + view.toLowerCase()}
          />
        </label>
        {view === "Architecture" && (
          <span>First 500 indexed relationships</span>
        )}
        {view === "Contexts" && <span>Latest 50 snapshots</span>}
      </div>
      {!count ? (
        <p className="empty">
          {query
            ? "No matches. Try another filter."
            : {
                Tasks: "Create a task to start tracking work.",
                Contexts: "Compile a context package to inspect its evidence.",
                Architecture:
                  "Index the project to explore detected relationships.",
                Memory: "Use memory add to record a claim with file evidence.",
              }[view]}
        </p>
      ) : null}
      {view === "Tasks" && current && (
        <div className="split">
          <div className="list">
            {tasks.map((t) => (
              <button
                className="row"
                key={t.task_id}
                aria-pressed={current === t}
                onClick={() => pick(t.task_id)}
              >
                <Status value={state(t)} />
                <strong>{t.objective}</strong>
                <span>
                  {t.role || "Any role"} / {t.owner || "Unassigned"}
                </span>
                <ChevronRight size={17} />
              </button>
            ))}
          </div>
          <article>
            <Status value={state(current)} />
            <h2>{current.objective}</h2>
            <div className="next">
              <CornerDownRight size={18} />
              <div>
                <b>Next action</b>
                <p>{current.next_action}</p>
              </div>
            </div>
            {current.acceptance_criteria.map((a, i) => (
              <p key={i}>
                <CheckCircle2 size={15} /> {a}
              </p>
            ))}
            {b.links
              .filter(
                (l) =>
                  l.task_id === current.task_id ||
                  l.prerequisite === current.task_id,
              )
              .map((l) => {
                const parent = l.task_id === current.task_id;
                const target = parent ? l.prerequisite : l.task_id;
                const other = b.tasks.find((t) => t.task_id === target);
                return (
                  <button
                    className="link"
                    key={target}
                    onClick={() => {
                      search("");
                      pick(target);
                    }}
                  >
                    <Workflow size={17} />
                    {parent ? "Requires" : "Precedes"} {other?.objective}{" "}
                    <ChevronRight size={15} />
                  </button>
                );
              })}
            <TaskHistory
              path={path + "/tasks/" + current.task_id}
              revision={revision}
            />
          </article>
        </div>
      )}
      {view === "Memory" &&
        claims.map((c) => (
          <article className="block" key={c.memory_id}>
            <Status value={c.status} />
            <h2>{c.topic}</h2>
            <p>{c.statement}</p>
            <code>
              {c.layer} / {c.rel_path}:{c.line}
            </code>
          </article>
        ))}
      {view === "Architecture" &&
        edges.map((e, i) => (
          <article className="edge" key={i}>
            <div>
              <strong>{e.source_symbol}</strong>
              <p>
                {e.source_file}:{e.line}
              </p>
            </div>
            <div>
              {e.kind}
              <ArrowRight size={18} />
            </div>
            <div>
              <strong>{e.target_symbol}</strong>
              <p>{e.target_file || "Unresolved file"}</p>
            </div>
            <div>
              {e.confidence_kind}
              <p>{e.provenance}</p>
            </div>
          </article>
        ))}
      {view === "Contexts" && snapshot && (
        <div className="split">
          <div className="list">
            {snapshots.map((s) => (
              <button
                key={s.snapshot_id}
                className="row"
                aria-pressed={snapshot === s}
                onClick={() => pick(s.snapshot_id)}
              >
                <strong>{s.task}</strong>
                <span>
                  {s.estimated_tokens} / {s.token_budget} tokens
                </span>
              </button>
            ))}
          </div>
          <article>
            <h2>{snapshot.task}</h2>
            <Context
              path={path + "/contexts/" + snapshot.snapshot_id}
              revision={revision}
            />
          </article>
        </div>
      )}
    </>
  );
}
function Status({ value }: { value: string }) {
  return (
    <span className={"badge " + value}>
      <CircleDashed size={14} />
      {value.replaceAll("_", " ")}
    </span>
  );
}
function TaskHistory({ path, revision }: { path: string; revision: number }) {
  const { data: d, error } = useRead<Detail>(path, revision);
  if (!d) return <p>{error || "Checking evidence..."}</p>;
  return (
    <>
      {d.stale_warnings.map((w, i) => (
        <p className="warning" key={i}>
          {w}
        </p>
      ))}
      {d.code_and_test_refs.map((r, i) => (
        <p key={i}>
          <FileCode2 size={16} /> {r.rel_path} / {r.freshness}
        </p>
      ))}
      <h3>Verification</h3>
      {!d.verification_history.length && <p>No checks recorded.</p>}
      {d.verification_history.map((v, i) => (
        <p key={i}>
          <Status value={v.result} /> {v.command} / {v.currency_status}
        </p>
      ))}
      <h3>Recent activity</h3>
      {d.recent_events.map((e, i) => (
        <div className="event" key={i}>
          <b>{e.actor}</b>
          <p>{e.summary}</p>
        </div>
      ))}
    </>
  );
}
function Context({ path, revision }: { path: string; revision: number }) {
  const { data, error } = useRead<{ valid: boolean; evidence: Evidence[] }>(
    path,
    revision,
  );
  return data ? (
    <>
      <Status value={data.valid ? "current" : "stale"} />
      {data.evidence.map((e, i) => (
        <p key={i}>
          {e.rel_path}:{e.line_start} / {e.provenance} / {e.confidence_kind}
        </p>
      ))}
    </>
  ) : (
    <p>{error || "Checking snapshot..."}</p>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
