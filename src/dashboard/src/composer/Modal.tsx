import { type ReactNode, useEffect, useRef } from "react";
import { createPortal } from "react-dom";

/**
 * One dialog at a time, closed by Escape or a press outside it. Focus goes back to what had it when it opened.
 *
 * Rendered into `document.body`: a dialog is laid out over the window, not inside whatever opened it.
 */
export function Modal({
  onClose, children, className = "", labelledBy,
}: { onClose: () => void; children: ReactNode; className?: string; labelledBy?: string }) {
  const close = useRef(onClose);
  close.current = onClose;
  const pressedOutside = useRef(false);

  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") close.current();
    };
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
      previous?.focus?.();
    };
  }, []);

  return createPortal(
    <div
      className="scrim"
      onPointerDown={(e) => { pressedOutside.current = e.target === e.currentTarget; }}
      onClick={(e) => { if (e.target === e.currentTarget && pressedOutside.current) onClose(); }}
    >
      <div className={`dialog ${className}`.trim()} role="dialog" aria-modal="true" aria-labelledby={labelledBy}>
        {children}
      </div>
    </div>,
    document.body,
  );
}
