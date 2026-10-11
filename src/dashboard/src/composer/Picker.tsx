import { useEffect, useRef, useState } from "react";

import { IconCheck, IconChevronDown } from "./Icons";
import { modelsOf } from "./lib";
import type { Engine } from "./types";

/** Engines as titles, their models as the choices; an unavailable engine's models are disabled with the reason. */
export function Picker({
  engines, engine, model, onPick,
}: { engines: Engine[]; engine: Engine; model: string | null; onPick: (engineId: string, model: string) => void }) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);

  const current = modelsOf(engine).find((m) => m.id === (model ?? "")) ?? modelsOf(engine)[0];

  useEffect(() => {
    if (!open) return;
    const outside = (e: MouseEvent) => { if (!root.current?.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("click", outside);
    return () => document.removeEventListener("click", outside);
  }, [open]);

  useEffect(() => {
    if (open) (menu.current?.querySelector<HTMLElement>(".picker-item.active") ?? menu.current?.querySelector<HTMLElement>(".picker-item:not(:disabled)"))?.focus();
  }, [open]);

  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Escape" && open) { setOpen(false); trigger.current?.focus(); return; }
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    if (!open) { setOpen(true); return; }
    const items = [...(menu.current?.querySelectorAll<HTMLElement>(".picker-item:not(:disabled)") ?? [])];
    const at = items.indexOf(document.activeElement as HTMLElement);
    items[(at + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length]?.focus();
  };

  return (
    <div className="picker" ref={root} onKeyDown={onKeyDown}>
      <button ref={trigger} type="button" className="picker-trigger" aria-haspopup="listbox" aria-expanded={open} aria-label="Model" onClick={() => setOpen(!open)}>
        <span className="picker-text"><small>{engine.label}</small><b>{current?.label}</b></span>
        <IconChevronDown />
      </button>
      {open && (
        <div ref={menu} className="picker-menu" role="listbox" aria-label="Model">
          {engines.map((e) => (
            <div key={e.id} className="picker-group" role="group" aria-label={e.label}>
              <div className="picker-title">{e.label}{e.unavailable && <em>unavailable</em>}</div>
              {modelsOf(e).map((m) => {
                const active = e.id === engine.id && m.id === (model ?? "");
                return (
                  <button
                    key={m.id} type="button" role="option" aria-selected={active}
                    className={`picker-item${active ? " active" : ""}`}
                    disabled={Boolean(e.unavailable)} title={e.unavailable ?? undefined}
                    onClick={() => { onPick(e.id, m.id); setOpen(false); trigger.current?.focus(); }}
                  >
                    <span><b>{m.label}</b>{m.description && <small>{m.description}</small>}</span>
                    <IconCheck />
                  </button>
                );
              })}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
