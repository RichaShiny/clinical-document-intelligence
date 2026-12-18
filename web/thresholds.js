'use strict';
(() => {
  const panel = document.createElement('div');
  panel.className = 'panel';
  panel.innerHTML = `
    <div class="eyebrow">HELD-OUT SIMULATION</div>
    <h2>How many sentences would enter review?</h2>
    <p>Explore the selected model on the full development test set. This does not
       change live inference. Use a separate policy split to choose thresholds.</p>
    <button id="simulate">Load threshold simulator</button>
    <p id="simulation-status" role="status"></p>
    <div id="simulation" hidden>
      <label>Review threshold <output id="cutoff" for="sweep"></output>
        <input type="range" id="sweep" min="0" step="1" style="width:100%;accent-color:var(--teal)">
      </label>
      <button id="restore">Reset to saved threshold</button>
      <div id="rates" aria-live="polite"></div>
    </div>`;
  $('performance').append(panel);

  function draw(data) {
    const slider = $('sweep');
    const start = data.points.findIndex(p => p.threshold === data.saved);
    slider.max = data.points.length - 1;
    slider.value = start;
    $('simulation-status').textContent = data.model + ' · ' + data.total.toLocaleString() + ' sentences';
    const update = () => {
      const p = data.points[slider.value];
      const value = p.threshold === data.saved ? p.threshold.toFixed(6) + ' (saved)' : p.threshold.toFixed(2);
      $('cutoff').textContent = value;
      slider.setAttribute('aria-valuetext', value);
      const rates = [['Recall', p.recall], ['Precision', p.precision], ['Sent to review', p.flagged / data.total]];
      $('rates').innerHTML = rates.map(([label, rate]) =>
        `<p>${label} · <strong>${rate === null ? 'Undefined' : pct(rate)}</strong>
        ${rate === null ? '' : `<progress aria-label="${label}" style="display:block;width:100%;accent-color:var(--teal)" max="1" value="${rate}"></progress>`}</p>`
      ).join('') + `<strong>${p.flagged.toLocaleString()} flagged · ${p.missed.toLocaleString()} missed positives</strong>`;
    };
    slider.oninput = update;
    $('restore').onclick = () => { slider.value = start; update(); };
    update();
    $('simulation').hidden = false;
  }

  $('simulate').onclick = async () => {
    $('simulate').disabled = true;
    $('simulation').hidden = true;
    $('simulation-status').textContent = 'Loading saved evaluation…';
    try {
      draw(await api('/v1/thresholds'));
    } catch (error) {
      $('simulation-status').textContent = error.message;
    } finally {
      $('simulate').disabled = false;
    }
  };
})();
