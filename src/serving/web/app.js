export const examples = [
  ['Clear contrast', 'The noodles were springy, the broth rich, and our server made us feel genuinely welcome. I would happily return.', 'We waited forty minutes for lukewarm soup. The noodles were mushy and nobody came back to check on us.'],
  ['Mixed feelings', 'The pasta was excellent, but the room was loud and our mains arrived twenty minutes apart. A frustrating evening despite the kitchen’s talent.', 'Nothing adventurous on the menu, but the roast chicken was well cooked and the service was warm. A dependable neighborhood dinner.'],
  ['A closer call', 'Brilliant dumplings and a lovely tea selection. The cramped seating and rushed service took some of the shine off.', 'A spacious, relaxed room with thoughtful service. The dumplings were pleasant, though I wished the filling had more flavor.']
];
export function viewResult(data) {
  if (!['text_a', 'text_b'].includes(data.preferred) || !['stable', 'canary'].includes(data.served_by) || !Number.isFinite(data.confidence) || data.confidence < 0 || data.confidence > 1 || !data.timing) throw new Error('The server returned an unexpected response.');
  return { title: `Review ${data.preferred === 'text_a' ? 'A' : 'B'} is predicted to correspond to a higher rating.`, score: data.confidence.toFixed(3), variant: data.served_by };
}
export function errorMessage(status) {
  return ({429: 'The demo is busy. Wait a few seconds before trying again.', 503: 'The model is unavailable, starting, or at capacity. Please try again later.', 504: 'The server timed out. Please try again later.', 422: 'Check that both reviews contain text and are at most 2,000 characters.'})[status] || 'The request failed. Please try again later.';
}
if (typeof document !== 'undefined') {
  const $ = id => document.getElementById(id);
  const a = $('text-a'), b = $('text-b');
  let busy = false;
  function edited() {
    $('count-a').textContent = `${a.value.length} / 2000`;
    $('count-b').textContent = `${b.value.length} / 2000`;
    $('result').hidden = true;
    $('status').textContent = 'Ready to compare. Results will describe these exact inputs.';
  }
  [a,b].forEach(input => input.addEventListener('input', edited));
  examples.forEach(([name, first, second]) => {
    const button = document.createElement('button'); button.type = 'button'; button.textContent = name;
    button.addEventListener('click', () => { if (busy) return; a.value = first; b.value = second; edited(); });
    $('examples').append(button);
  });
  $('swap').onclick = () => { if (!busy) { [a.value,b.value] = [b.value,a.value]; edited(); } };
  fetch('/health').then(r => r.json()).then(d => { $('health').textContent = d.status === 'ok' ? '● MODEL READY' : '○ MODEL UNAVAILABLE / MAY BE STARTING'; }).catch(() => { $('health').textContent = '○ BACKEND UNREACHABLE'; });
  $('compare-form').addEventListener('submit', async event => {
    event.preventDefault(); if (busy) return;
    if (![a,b].every(input => input.value.trim() && input.value.length <= 2000)) { $('status').textContent = 'Enter a non-blank review in both fields (maximum 2,000 characters each).'; return; }
    busy = true; $('result').hidden = true;
    const controls = [...document.querySelectorAll('form button, textarea, #examples button')];
    controls.forEach(c => c.disabled = true); $('compare').textContent = 'Comparing…'; $('compare-form').setAttribute('aria-busy','true');
    $('status').textContent = 'Waiting for the model. Your comparison may share a batch with other requests.';
    const slow = setTimeout(() => { $('status').textContent = 'Still waiting. The service may be starting or handling other requests; no result has been returned yet.'; }, 4000);
    const controller = new AbortController(); const timeout = setTimeout(() => controller.abort(), 25000);
    const start = performance.now();
    try {
      const response = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({text_a:a.value,text_b:b.value}), signal:controller.signal});
      if (!response.ok) throw new Error(errorMessage(response.status));
      const data = await response.json(); const elapsed = performance.now()-start; const view = viewResult(data);
      $('result-title').textContent = view.title; $('score').textContent = view.score; $('variant').textContent = view.variant; $('latency').textContent = `${elapsed.toFixed(0)} ms`;
      $('telemetry').replaceChildren();
      const values = [['Route', data.route], ['Actual batch size',data.timing.batch_size], ...[['Queue / request','queue_ms'],['Compute lock / batch','lock_wait_ms'],['Tokenization / batch','tokenization_ms'],['Device transfer / batch','transfer_ms'],['Model + softmax / batch','model_ms'],['Server / request','server_ms']].map(([label,key]) => [label, Number.isFinite(data.timing[key]) ? `${data.timing[key].toFixed(2)} ms` : 'Not reported'])];
      values.forEach(([label,value]) => { const row = document.createElement('div'); const term = document.createElement('span'); const val = document.createElement('strong'); term.textContent = label; val.textContent = value ?? 'Not reported'; row.append(term,val); $('telemetry').append(row); });
      $('result').hidden = false; $('status').textContent = 'Comparison complete. This is a model prediction, not a verified rating.';
    } catch (error) { $('status').textContent = error.name === 'AbortError' ? 'The browser timed out after 25 seconds. No prediction is available. Please try later.' : error instanceof TypeError ? 'Cannot reach the backend. Check your connection or try later.' : error.message; }
    finally { clearTimeout(slow); clearTimeout(timeout); busy = false; controls.forEach(c => c.disabled = false); $('compare').textContent = 'Compare reviews ↗'; $('compare-form').setAttribute('aria-busy','false'); }
  });
}
