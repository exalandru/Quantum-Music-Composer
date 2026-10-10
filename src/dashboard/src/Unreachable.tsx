/**
 * What this page shows when the server that served it has gone away: the Restart button stops it for a moment, the
 * menubar app can stop it outright, and a tab left open overnight outlives any number of restarts.
 *
 * It says how to start one rather than only that it could not connect, because nothing on this page can start it. The
 * shell keeps polling behind this, so it disappears on its own when the server answers again.
 */
export function Unreachable({ reason }: { reason: string }) {
  return (
    <main className="unreachable">
      <header>
        <h1>Quantum Music Composer</h1>
        <span className="pill pill-down">Not responding</span>
      </header>

      <section className="card">
        <h2>The server is not answering.</h2>
        <p className="muted">{reason}</p>
        <p>
          Start it from the <strong>QMC</strong> menubar app, or run:
        </p>
        <pre>
          <code>qmc serve</code>
        </pre>
        <p className="muted">
          This page reconnects on its own; there is nothing to click. If a restart was just requested, it should return
          within a few seconds.
        </p>
      </section>
    </main>
  );
}
