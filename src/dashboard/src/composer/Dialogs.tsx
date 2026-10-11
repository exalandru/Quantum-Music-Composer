import { useState } from "react";

import { messageOf } from "./api";
import { Modal } from "./Modal";

/** Ask a name; `save` may refuse, and what it says is shown in the dialog. */
export function NameDialog({
  title, value, onSave, onClose,
}: { title: string; value: string; onSave: (name: string) => Promise<void>; onClose: () => void }) {
  const [name, setName] = useState(value);
  const [error, setError] = useState<string | null>(null);
  const go = async () => {
    if (!name.trim()) return;
    try {
      await onSave(name.trim());
      onClose();
    } catch (cause) {
      setError(messageOf(cause));
    }
  };
  return (
    <Modal onClose={onClose} labelledBy="dialog-title">
      <h2 id="dialog-title">{title}</h2>
      <input
        autoFocus maxLength={80} placeholder="Project name" aria-label="Project name" value={name}
        onFocus={(e) => e.currentTarget.select()}
        onChange={(e) => setName(e.target.value)}
        onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); void go(); } }}
      />
      {error && <div className="dialog-error">{error}</div>}
      <div className="btns">
        <button type="button" onClick={onClose}>Cancel</button>
        <button type="button" className="primary" onClick={() => void go()}>Save</button>
      </div>
    </Modal>
  );
}

/** The question before something is deleted. Cancel has the focus: Enter must never destroy anything. */
export function ConfirmDialog({
  title, body, confirm, onConfirm, onClose,
}: { title: string; body: string; confirm: string; onConfirm: () => Promise<void>; onClose: () => void }) {
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const go = async () => {
    setBusy(true);
    try {
      await onConfirm();
      onClose();
    } catch (cause) {
      setError(messageOf(cause));
      setBusy(false);
    }
  };
  return (
    <Modal onClose={onClose} labelledBy="dialog-title">
      <h2 id="dialog-title">{title}</h2>
      <p>{body}</p>
      {error && <div className="dialog-error">{error}</div>}
      <div className="btns">
        <button type="button" autoFocus onClick={onClose}>Cancel</button>
        <button type="button" className="danger" disabled={busy} onClick={() => void go()}>{confirm}</button>
      </div>
    </Modal>
  );
}
