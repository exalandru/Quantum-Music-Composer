import { IconChevron, IconEdit, IconGear, IconLock, IconPlus, IconTrash } from "./Icons";
import { ago, markOf, plural } from "./lib";
import type { Project, ServerStatus } from "./types";

export function Rail({
  projects, activeId, collapsed, status, onToggle, onSelect, onNew, onRename, onDelete, onLock,
}: {
  projects: Project[]; activeId: string | null; collapsed: boolean; status: ServerStatus | null;
  onToggle: () => void; onSelect: (id: string) => void; onNew: () => void;
  onRename: (p: Project) => void; onDelete: (p: Project) => void;
  /** Present when the composer has a password to sign out of. */
  onLock?: () => void;
}) {
  const busy = status?.state === "running";
  const pill = !status ? "Offline" : busy ? `Generating${status.queued ? ` +${status.queued}` : ""}` : "Idle";
  const pillTitle = busy ? [status.stage, status.queued ? `${status.queued} waiting` : ""].filter(Boolean).join(" · ") : "Nothing is being made";
  const label = collapsed ? "Expand the sidebar" : "Collapse the sidebar";

  return (
    <aside className={`rail${collapsed ? " collapsed" : ""}`} aria-label="Projects">
      <div className="rail-head">
        <img className="rail-icon" src="/dashboard/icon.png" alt="" aria-hidden="true" width={28} height={28} />
        <h1 title="Quantum Music Composer"><span aria-hidden="true">QMC</span><span className="sr-only">Quantum Music Composer</span></h1>
        <button type="button" className="rail-toggle" aria-label={label} title={label} onClick={onToggle}><IconChevron collapsed={collapsed} /></button>
      </div>
      <button type="button" className="new" title="New project" onClick={onNew}><IconPlus /><span>New project</span></button>
      <div className="rail-label">Projects</div>
      <div className="rail-list">
        {projects.map((p) => {
          const mark = markOf(p);
          return (
            <div
              key={p.id} className={`proj${p.id === activeId ? " active" : ""}`} role="button" tabIndex={0}
              title={p.title} aria-current={p.id === activeId}
              onClick={() => onSelect(p.id)}
              onKeyDown={(e) => { if (e.target === e.currentTarget && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); onSelect(p.id); } }}
            >
              <div className="mark" style={{ background: mark.background }}>{mark.letter}</div>
              <div className="rail-text"><b>{p.title}</b><span className="rail-meta">{plural(p.count, "track")} · {ago(p.updated_at)}</span></div>
              <div className="rail-actions">
                <button type="button" aria-label={`Rename ${p.title}`} title="Rename" onClick={(e) => { e.stopPropagation(); onRename(p); }}><IconEdit /></button>
                <button type="button" className="del" aria-label={`Delete ${p.title}`} title="Delete" onClick={(e) => { e.stopPropagation(); onDelete(p); }}><IconTrash /></button>
              </div>
            </div>
          );
        })}
      </div>
      <div className="rail-foot">
        <span className={`pill${busy ? " busy" : ""}`} title={pillTitle}><i /><span className="foot-text">{pill}</span></span>
        {onLock && (
          <button type="button" className="rail-lock" title="Lock the composer" aria-label="Lock the composer" onClick={onLock}><IconLock /></button>
        )}
        <a href="/dashboard/" title="Dashboard" target="_blank" rel="noreferrer"><IconGear /><span className="foot-text">Dashboard</span></a>
      </div>
    </aside>
  );
}
