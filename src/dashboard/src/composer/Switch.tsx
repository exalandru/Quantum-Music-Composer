/** A boolean is a sentence with a switch hard right: `role="switch"`, never a checkbox. */
export function SwitchRow({ id, label, on, onChange }: { id: string; label: string; on: boolean; onChange: (next: boolean) => void }) {
  return (
    <div className="switch-row">
      <span>{label}</span>
      <button id={id} type="button" role="switch" className="switch" aria-checked={on} aria-label={label} onClick={() => onChange(!on)} />
    </div>
  );
}
